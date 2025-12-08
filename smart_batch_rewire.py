import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Robust env loading
load_dotenv(find_dotenv(), override=True)

# =========================================================
# 🔑 CONFIGURATION & API KEYS
# =========================================================
# 1. PASTE YOUR KEYS HERE. The script will rotate through them automatically.
API_KEYS = [
    "REMOVED",
    "REMOVED",
    "REMOVED",
    "REMOVED",

]
# Clean up list (remove None/Empty)
API_KEYS = [k for k in API_KEYS if k]

STATS_FILE = "batch_rewiring_stats.md"
STATE_FILE = "rewired_state.json"
MODEL_NAME = "gemini-2.0-flash" # Fast and capable

# =========================================================
# 🛠️ UTILITY CLASSES
# =========================================================

class KeyManager:
    """Handles Round-Robin Key Rotation on Quota Errors."""
    def __init__(self, keys):
        self.keys = keys
        self.current_idx = 0

    def get_current_key(self):
        if not self.keys: return None
        return self.keys[self.current_idx]

    def rotate(self):
        if not self.keys: return None
        self.current_idx = (self.current_idx + 1) % len(self.keys)
        print(f"   🔄 Switching to API Key #{self.current_idx + 1}...")
        return self.get_current_key()

    def get_llm(self):
        """Returns a ChatModel instance using the current key."""
        return ChatGoogleGenerativeAI(
            model=MODEL_NAME, 
            temperature=0, 
            google_api_key=self.get_current_key()
        )

class StateManager:
    """Tracks processed nodes to enable 'Resume' functionality."""
    def __init__(self):
        self.processed_ids = set()
        self.load_state()

    def load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'r') as f:
                    data = json.load(f)
                    self.processed_ids = set(data.get('processed_ids', []))
                print(f"📂 Loaded previous state: {len(self.processed_ids)} nodes already processed.")
            except:
                print("⚠️ Could not load state file. Starting fresh.")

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

# Initialize Managers
key_mgr = KeyManager(API_KEYS)
state_mgr = StateManager()
stats = StatsTracker()

print("🔌 Connecting to Brain...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    print("✅ Connected.")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    exit(1)

parser = JsonOutputParser()

# =========================================================
# 🧠 THE LOGIC CORE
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

⛔ STRICT NEGATIVE CONSTRAINTS (DO NOT VIOLATE):
1. NO 'DAISY CHAINS' FOR LISTS: Do NOT link 'Buy Shampoo' -> NEXT_STEP -> 'Buy Perfume'. These are siblings, not steps.
2. NO 'CONTAINER CONFUSION': Do NOT link 'Shopping Order' -> NEXT_STEP -> 'Bread'. Use CONTAINS (which already exists).
3. NO 'TRIVIAL SIMILARITY': Do NOT link 'Rice Recipe' -> RELATED_TO -> 'Shake Recipe' just because both are food.
4. NO 'FALSE DEPENDENCIES': Do NOT use NEXT_STEP unless Task A *physically prevents* Task B from starting.

✅ DIRECTION RULES:
- If Source logically owns Target (e.g. Project -> Task), use "FORWARD".
- If Target logically owns Source (e.g. Bread -> Groceries), use "REVERSE".
- If Symmetric (e.g. Concept <-> Concept), use "FORWARD".
"""

BATCH_PROMPT = PromptTemplate(
    template="""
    You are the Synapse Architect. Analyze these candidate pairs.
    For each pair, decide if they should be connected based on the Standards.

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
            "properties": {{ "nuance": "MAX 5 WORDS explanation" }}
        }}
    ]
    """,
    input_variables=["pairs_data"]
)

def run_batch_architect():
    print("\n🧠 Scanning for synapses...")
    
    # 1. Fetch Source Nodes (Only processed if not in state file)
    # We fetch ALL, but filter in Python to save DB hits
    nodes = graph.query("""
    MATCH (n:Node) 
    WHERE n.embedding IS NOT NULL AND n.semantic_text IS NOT NULL
      AND NOT n:Domain AND NOT n:Area AND NOT n:Me
    RETURN elementId(n) as id, n.name as name, n.semantic_text as text, n.embedding as vector, labels(n) as labels
    """)
    
    # Filter out already processed nodes
    pending_nodes = [n for n in nodes if not state_mgr.is_processed(n['id'])]
    print(f"   Total Nodes: {len(nodes)} | Already Done: {len(nodes) - len(pending_nodes)} | To Process: {len(pending_nodes)}")

    batch_buffer = []
    BATCH_SIZE = 5

    for i, source in enumerate(pending_nodes):
        if (i+1) % 10 == 0: 
            print(f"   Processed {i+1} source nodes...")
            state_mgr.save_state() # Autosave progress
        
        # 2. Find Candidates (Vector Search)
        # CRITICAL: The query ensures we don't fetch nodes ALREADY connected
        candidates_query = """
        MATCH (source) WHERE elementId(source) = $source_id
        CALL db.index.vector.queryNodes('virtual_mind_index', 4, $vector)
        YIELD node as target, score
        WHERE score > 0.82 
          AND elementId(target) <> $source_id
          AND NOT (target)--(source)  // <--- IGNORE EXISTING CONNECTIONS
          AND NOT target:Domain AND NOT target:Area AND NOT target:Me
          AND NOT (target:Entity AND source:Entity) 
        RETURN elementId(target) as id, target.name as name, target.semantic_text as text, labels(target) as labels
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
                
                # Rate Limit Logic
                print("      ⏳ Cooling down (5s)...")
                time.sleep(5.0) 
        
        # Mark source as done so we don't check it again next run
        state_mgr.mark_processed(source['id'])

    # Process remaining items in buffer
    if batch_buffer:
        process_batch(batch_buffer)

def process_batch(batch):
    pairs_text = []
    for item in batch:
        pairs_text.append(f"""
        PAIR {item['pair_id']}:
        NODE A: {item['source']['name']} ({item['source']['text'][:80]}...)
        NODE B: {item['target']['name']} ({item['target']['text'][:80]}...)
        """)
    
    formatted_input = "\n".join(pairs_text)
    
    # Retry Loop for Key Rotation
    max_retries = len(key_mgr.keys) + 1
    response = None

    for attempt in range(max_retries):
        try:
            llm = key_mgr.get_llm()
            chain = BATCH_PROMPT | llm | parser
            response = chain.invoke({"pairs_data": formatted_input})
            break # Success!
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                print(f"      ⚠️ Quota hit on Key #{key_mgr.current_idx + 1}. Rotating...")
                key_mgr.rotate()
                time.sleep(2)
            else:
                print(f"      ❌ Non-Quota Error: {e}")
                stats.errors.append(str(e))
                return # Skip batch on fatal error

    if not response: return

    # Ensure list format
    if not isinstance(response, list): response = [response]

    for decision in response:
        idx = decision.get('pair_id', 0)
        if idx >= len(batch): continue
        
        data = batch[idx]
        src = data['source']
        tgt = data['target']

        if decision.get('should_connect'):
            # Sanitize Relationship Type
            raw_rel = decision.get('relationship', 'RELATED_TO')
            rel_type = "RELATED_TO" if not raw_rel else raw_rel.upper().replace(" ", "_")
            if not rel_type.replace("_", "").isalnum(): rel_type = "RELATED_TO"

            # Handle Direction
            direction = decision.get('direction', 'FORWARD')
            
            # Enforce "Nuance" limit
            props = decision.get('properties', {})
            if 'nuance' in props:
                props['nuance'] = " ".join(props['nuance'].split()[:5]) # Truncate to 5 words

            # Construct Query based on Direction
            if direction == 'REVERSE':
                # Target -> Source (B -> A)
                cypher = f"""
                MATCH (a), (b) WHERE elementId(a) = $aid AND elementId(b) = $bid
                MERGE (b)-[r:`{rel_type}`]->(a)
                SET r += $props, r.ai_generated = true
                """
                arrow = f"<--[{rel_type}]--"
            else:
                # Source -> Target (A -> B)
                cypher = f"""
                MATCH (a), (b) WHERE elementId(a) = $aid AND elementId(b) = $bid
                MERGE (a)-[r:`{rel_type}`]->(b)
                SET r += $props, r.ai_generated = true
                """
                arrow = f"--[{rel_type}]-->"

            try:
                graph.query(cypher, params={"aid": src['id'], "bid": tgt['id'], "props": props})
                msg = f"{src['name']} {arrow} {tgt['name']}"
                print(f"      ✨ {msg}")
                stats.created_links.append(msg)
            except Exception as e:
                print(f"      ⚠️ Write Error: {e}")

if __name__ == "__main__":
    try:
        run_batch_architect()
    finally:
        state_mgr.save_state()
        stats.save_stats()
        print(f"🎉 Complete. Stats saved to {STATS_FILE}")