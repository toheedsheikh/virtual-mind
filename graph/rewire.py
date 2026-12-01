# Asks Gemini to propose better links for nodes in small batches. Set GOOGLE_API_KEYS in 
# .env (comma separated) and it rotates through them when one hits the free-tier limit. 
# Progress is saved in rewired_state.json so a run can be resumed.

import os
import json
import time
import re
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Robust env loading
load_dotenv(find_dotenv(), override=True)

# =========================================================
# CONFIGURATION & API KEYS
# =========================================================
# one or more Gemini keys, comma separated in .env
API_KEYS = [k.strip() for k in os.getenv("GOOGLE_API_KEYS", "").split(",") if k.strip()]

STATS_FILE = "batch_rewiring_stats.md"
STATE_FILE = "rewired_state.json"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# === TUNING FOR FREE TIER ===
BATCH_SIZE = 5          # Reduced from 5 to 3 to save tokens
COOL_DOWN_SECONDS = 10  # Increased from 5 to 10
MAX_RETRIES = len(API_KEYS) * 2 # Try every key twice before giving up

# =========================================================
# UTILITY CLASSES
# =========================================================

class KeyManager:
    """Handles Round-Robin Key Rotation."""
    def __init__(self, keys):
        self.keys = keys
        self.current_idx = 0

    def get_current_key(self):
        if not self.keys: return None
        return self.keys[self.current_idx]

    def rotate(self):
        if not self.keys: return None
        self.current_idx = (self.current_idx + 1) % len(self.keys)
        print(f"      Switching to API Key #{self.current_idx + 1}...")
        return self.get_current_key()

    def get_llm(self):
        return ChatGoogleGenerativeAI(
            model=MODEL_NAME, 
            temperature=0, 
            google_api_key=self.get_current_key()
        )

class StateManager:
    """Tracks processed nodes to enable 'Resume'."""
    def __init__(self):
        self.processed_ids = set()
        self.load_state()

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'r') as f:
                    data = json.load(f)
                    self.processed_ids = set(data.get('processed_ids', []))
                print(f"Loaded previous state: {len(self.processed_ids)} nodes done.")
            except:
                print("Could not load state file. Starting fresh.")

    def mark_processed(self, node_id):
        self.processed_ids.add(node_id)
        
    def is_processed(self, node_id):
        return node_id in self.processed_ids

    def save_state(self):
        with open(STATE_FILE, 'w') as f:
            json.dump({'processed_ids': list(self.processed_ids)}, f)

class StatsTracker:
    def __init__(self):
        self.start_time = datetime.now()
        self.created_links = []
        self.errors = []

    def save_stats(self):
        duration = datetime.now() - self.start_time
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            f.write(f"# Final Rewiring Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Duration:** {duration}\n\n")
            f.write(f"## Created Connections ({len(self.created_links)})\n")
            for link in self.created_links:
                f.write(f"- {link}\n")
            f.write(f"\n## Errors ({len(self.errors)})\n")
            for err in self.errors:
                f.write(f"- {err}\n")

key_mgr = KeyManager(API_KEYS)
state_mgr = StateManager()
stats = StatsTracker()

print("Connecting to Brain...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    print("Connected.")
except Exception as e:
    print(f"Connection Failed: {e}")
    exit(1)

parser = JsonOutputParser()

# =========================================================
# PROMPT
# =========================================================

STANDARD_TEXT = """
OFFICIAL RELATIONSHIP STANDARDS:
- HAS_TASK (Me -> Action)
- ADVANCES_GOAL (Action -> Concept)
- REQUIRES (Action -> Resource)
- ACQUIRES (Action -> Entity)
- REALIZES_IDEA (Project -> Concept)
- TEACHES (Resource -> Concept)
- INSPIRES (Resource -> Concept)
- AUTHORED (Entity -> Resource)
- ASSOCIATED_WITH (Concept <-> Entity)
- RELATED_TO (Fallback)

STRICT NEGATIVE CONSTRAINTS:
1. NO 'DAISY CHAINS': Do NOT link 'Buy Shampoo' -> NEXT_STEP -> 'Buy Perfume'.
2. NO 'CONTAINER CONFUSION': Do NOT link 'Order' -> NEXT_STEP -> 'Bread'. Use CONTAINS.
3. NO 'TRIVIAL SIMILARITY': Do NOT link 'Rice' -> RELATED_TO -> 'Shake'.
4. NO 'FALSE DEPENDENCIES': Do NOT use NEXT_STEP for lists.

DIRECTION RULES:
- Source owns Target -> "FORWARD"
- Target owns Source -> "REVERSE"
- Symmetric -> "FORWARD"
"""

BATCH_PROMPT = PromptTemplate(
    template="""
    You are the Synapse Architect. Analyze these candidate pairs.
    For each pair, decide if they should be connected.

    """ + STANDARD_TEXT + """

    CANDIDATE PAIRS:
    {pairs_data}

    OUTPUT JSON (List of Objects):
    [
        {{
            "pair_id": 1,
            "should_connect": true,
            "relationship": "TYPE",
            "direction": "FORWARD" or "REVERSE",
            "properties": {{ "nuance": "MAX 5 WORDS" }}
        }}
    ]
    """,
    input_variables=["pairs_data"]
)

def run_batch_architect():
    print("\nScanning for synapses...")
    
    # 1. Fetch Source Nodes (Optimized)
    # Only fetch ID/Vector to keep memory low, fetch text later if needed? 
    # Actually, we need text for the prompt.
    nodes = graph.query("""
    MATCH (n:Node) 
    WHERE n.embedding IS NOT NULL AND n.semantic_text IS NOT NULL
      AND NOT n:Domain AND NOT n:Area AND NOT n:Me
    RETURN elementId(n) as id, n.name as name, n.semantic_text as text, n.embedding as vector
    """)
    
    pending_nodes = [n for n in nodes if not state_mgr.is_processed(n['id'])]
    print(f"   Nodes to Process: {len(pending_nodes)}")

    batch_buffer = []

    for i, source in enumerate(pending_nodes):
        if (i+1) % 5 == 0: 
            print(f"   Processed {i+1} nodes... Autosaving.")
            state_mgr.save_state()
        
        # 2. Find Candidates
        candidates_query = """
        MATCH (source) WHERE elementId(source) = $source_id
        CALL db.index.vector.queryNodes('virtual_mind_index', 4, $vector)
        YIELD node as target, score
        WHERE score > 0.82 
          AND elementId(target) <> $source_id
          AND NOT (target)--(source)
          AND NOT target:Domain AND NOT target:Area AND NOT target:Me
          AND NOT (target:Entity AND source:Entity) 
        RETURN elementId(target) as id, target.name as name, target.semantic_text as text
        """
        
        try:
            candidates = graph.query(candidates_query, params={"vector": source['vector'], "source_id": source['id']})
        except Exception as e:
            continue

        for target in candidates:
            batch_buffer.append({
                "pair_id": len(batch_buffer),
                "source": source,
                "target": target
            })

            # 3. Process Batch
            if len(batch_buffer) >= BATCH_SIZE:
                process_batch(batch_buffer)
                batch_buffer = [] 
                
                print(f"      Cooling down ({COOL_DOWN_SECONDS}s)...")
                time.sleep(COOL_DOWN_SECONDS)
        
        state_mgr.mark_processed(source['id'])

    # Flush remaining
    if batch_buffer:
        process_batch(batch_buffer)

def process_batch(batch):
    # Prepare Prompt Input
    pairs_text = []
    for item in batch:
        # TRUNCATE TEXT to save tokens! (Max 60 chars)
        s_text = item['source']['text'][:60].replace("\n", " ")
        t_text = item['target']['text'][:60].replace("\n", " ")
        
        pairs_text.append(f"""
        PAIR {item['pair_id']}:
        A: {item['source']['name']} ({s_text}...)
        B: {item['target']['name']} ({t_text}...)
        """)
    
    formatted_input = "\n".join(pairs_text)
    
    # Retry Loop with Rotation
    response = None
    keys_tried = 0

    while keys_tried < MAX_RETRIES:
        try:
            llm = key_mgr.get_llm()
            chain = BATCH_PROMPT | llm | parser
            response = chain.invoke({"pairs_data": formatted_input})
            break # Success!
        except Exception as e:
            keys_tried += 1
            error_str = str(e).lower()
            
            if "429" in error_str or "quota" in error_str:
                print(f"      Quota hit on Key #{key_mgr.current_idx + 1}.")
                key_mgr.rotate()
                
                # Check for "retry in X seconds"
                retry_match = re.search(r"retry in (\d+)", error_str)
                wait_time = int(retry_match.group(1)) if retry_match else 5
                
                # If we cycled through ALL keys, force a long sleep
                if keys_tried % len(key_mgr.keys) == 0:
                    print("      ALL KEYS EXHAUSTED. Sleeping 60s...")
                    time.sleep(60)
                else:
                    time.sleep(2)
            else:
                print(f"      Non-Quota Error: {e}")
                return # Skip batch

    if not response: return

    if not isinstance(response, list): response = [response]

    for decision in response:
        idx = decision.get('pair_id', 0)
        if idx >= len(batch): continue
        
        data = batch[idx]
        src = data['source']
        tgt = data['target']

        if decision.get('should_connect'):
            # Sanitize & Logic (Same as before)
            raw_rel = decision.get('relationship', 'RELATED_TO')
            rel_type = "RELATED_TO" if not raw_rel else raw_rel.upper().replace(" ", "_")
            if not rel_type.replace("_", "").isalnum(): rel_type = "RELATED_TO"
            
            direction = decision.get('direction', 'FORWARD')
            props = decision.get('properties', {})
            if 'nuance' in props:
                props['nuance'] = " ".join(props['nuance'].split()[:5])

            if direction == 'REVERSE':
                cypher = f"""
                MATCH (a), (b) WHERE elementId(a) = $aid AND elementId(b) = $bid
                MERGE (b)-[r:`{rel_type}`]->(a)
                SET r += $props, r.ai_generated = true
                """
                arrow = f"<--[{rel_type}]--"
            else:
                cypher = f"""
                MATCH (a), (b) WHERE elementId(a) = $aid AND elementId(b) = $bid
                MERGE (a)-[r:`{rel_type}`]->(b)
                SET r += $props, r.ai_generated = true
                """
                arrow = f"--[{rel_type}]-->"

            try:
                graph.query(cypher, params={"aid": src['id'], "bid": tgt['id'], "props": props})
                msg = f"{src['name']} {arrow} {tgt['name']}"
                print(f"      {msg}")
                stats.created_links.append(msg)
            except Exception as e:
                print(f"      Write Error: {e}")

if __name__ == "__main__":
    try:
        run_batch_architect()
    finally:
        state_mgr.save_state()
        stats.save_stats()
        print(f"Complete. Stats saved to {STATS_FILE}")