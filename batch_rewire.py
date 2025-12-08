
import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

STATS_FILE = "batch_rewiring_stats.md"

class StatsTracker:
    def __init__(self):
        self.start_time = datetime.now()
        self.processed_batches = 0
        self.created_links = []
        self.labeled_nodes = []
        self.errors = []

    def save_stats(self):
        duration = datetime.now() - self.start_time
        with open(STATS_FILE, "w", encoding="utf-8") as f:
            f.write(f"# Batch Rewiring Report\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Duration:** {duration}\n\n")
            f.write(f"## Created Connections ({len(self.created_links)})\n")
            for link in self.created_links:
                f.write(f"- {link}\n")
            f.write(f"\n## Errors ({len(self.errors)})\n")
            for err in self.errors:
                f.write(f"- {err}\n")

stats = StatsTracker()

print("🔌 Connecting to Brain for BATCH Rewiring...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # ⬇️ USING THE VERIFIED MODEL WITH BATCHING TO FIX RATE LIMITS
    # Configured to use the model selected in .env (likely gemini-2.5-flash-lite)
    model_name = os.getenv("MODEL_NAME", "gemini-2.5-flash-lite")
    print(f"   Using LLM: {model_name}")
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0) 
    print("✅ Connected.")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    exit(1)

parser = JsonOutputParser()

# =========================================================
# THE BATCH PROMPT (Analyzes 5 pairs at once)
# =========================================================
STANDARD_TEXT = """
OFFICIAL STANDARDS:
- HAS_TASK (Me -> Action)
- ADVANCES_GOAL (Action -> Concept)
- IMPACTS (Action -> Event)
- REQUIRES (Action -> Resource)
- ACQUIRES (Action -> Entity)
- REALIZES_IDEA (Project -> Concept)
- TEACHES (Resource -> Concept)
- KNOWS (Entity -> Entity)
- INSPIRES (Resource -> Concept)
- AUTHORED (Entity -> Resource)
- NEXT_STEP (Action -> Action)
- ASSOCIATED_WITH (Concept <-> Entity)
- RELATED_TO (Fallback)

⛔ NEGATIVE CONSTRAINTS (CRITICAL):
- NO TRIVIAL SIMILARITY (e.g. Ghee -> Butter).
- NO INGREDIENT CLUTTER.
- ONLY STRATEGIC/FUNCTIONAL LINKS.
✅ ALLOWED CONNECTIONS:
- LOGIC: Strict Dependencies & Sequences (e.g., 'Compile Code' -> 'Run Test').
  *CRITICAL: Do NOT use NEXT_STEP for checklist items. Use RELATED_TO or ASSOCIATED_WITH instead.*
- GOALS: Action -> Concept (e.g., 'Run' -> 'Fitness').
- SOCIAL: Person -> Person (e.g., Knows, Works With).
- FUNCTIONAL: Task -> Tool (e.g., Write Code -> Requires Laptop).
- AUTHORSHIP: Creator -> Creation (e.g., Author -> Book).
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
            "properties": {{ "nuance": "..." }},
            "node_a_new_label": "Label" or null,
            "node_b_new_label": "Label" or null
        }},
        ...
    ]
    """,
    input_variables=["pairs_data"]
)

def run_batch_architect():
    print("\n🧠 Scanning for synapses (Batch Mode)...")
    
    # 1. Fetch Source Nodes
    nodes = graph.query("""
    MATCH (n:Node) 
    WHERE n.embedding IS NOT NULL AND n.semantic_text IS NOT NULL
      AND NOT n:Domain AND NOT n:Area AND NOT n:Me
    RETURN elementId(n) as id, n.name as name, n.semantic_text as text, n.embedding as vector, labels(n) as labels
    """)
    print(f"   Targeting {len(nodes)} source nodes...")

    # We will buffer candidates and send them in chunks
    batch_buffer = []
    BATCH_SIZE = 5

    for i, source in enumerate(nodes):
        if (i+1) % 10 == 0: print(f"   Processed {i+1} source nodes...")
        
        # 2. Find Candidates for this source
        # Added NEGATIVE FILTER to prevent Entity-Entity clutter at the query level
        candidates_query = """
        MATCH (source) WHERE elementId(source) = $source_id
        CALL db.index.vector.queryNodes('virtual_mind_index', 4, $vector)
        YIELD node as target, score
        WHERE score > 0.82 
          AND elementId(target) <> $source_id
          AND NOT (target)--(source)
          AND NOT target:Domain AND NOT target:Area AND NOT target:Me
          AND NOT (target:Entity AND source:Entity) 
        RETURN elementId(target) as id, target.name as name, target.semantic_text as text, labels(target) as labels
        """
        
        try:
            candidates = graph.query(candidates_query, params={"vector": source['vector'], "source_id": source['id']})
        except Exception as e:
            continue

        for target in candidates:
            # Add to buffer
            batch_buffer.append({
                "pair_id": len(batch_buffer),
                "source": source,
                "target": target
            })

            # 3. Process Batch when full
            if len(batch_buffer) >= BATCH_SIZE:
                process_batch(batch_buffer)
                batch_buffer = [] # Clear buffer
                
                # === RATE LIMIT CALCULATION ===
                # Limit: 10 Requests Per Minute (1 req every 6s)
                # We processed 5 items in 1 request.
                # Sleeping 8s ensures we never exceed ~7.5 RPM.
                print("      ⏳ Cooling down (8s)...")
                time.sleep(8.0) 

def process_batch(batch):
    # Format data for LLM
    pairs_text = []
    for item in batch:
        pairs_text.append(f"""
        PAIR {item['pair_id']}:
        NODE A: {item['source']['name']} ({item['source']['text'][:100]}...) [Labels: {item['source']['labels']}]
        NODE B: {item['target']['name']} ({item['target']['text'][:100]}...) [Labels: {item['target']['labels']}]
        """)
    
    formatted_input = "\n".join(pairs_text)

    try:
        chain = BATCH_PROMPT | llm | parser
        response = chain.invoke({"pairs_data": formatted_input})
        
        # Ensure list format
        if not isinstance(response, list):
            response = [response]

        for decision in response:
            idx = decision.get('pair_id', 0)
            if idx >= len(batch): continue
            
            data = batch[idx]
            src = data['source']
            tgt = data['target']

            # Labels
            if decision.get('node_a_new_label'):
                lbl = decision['node_a_new_label']
                if lbl in ["Action", "Concept", "Resource", "Entity", "Event"]:
                    graph.query(f"MATCH (n) WHERE elementId(n) = $id SET n:{lbl}", params={'id': src['id']})

            # Connection
            if decision.get('should_connect'):
                rel_type = decision.get('relationship', 'RELATED_TO').upper().replace(" ", "_")
                props = decision.get('properties', {})
                
                graph.query(f"""
                MATCH (a), (b) WHERE elementId(a) = $aid AND elementId(b) = $bid
                MERGE (a)-[r:`{rel_type}`]->(b)
                SET r += $props, r.ai_generated = true
                """, params={"aid": src['id'], "bid": tgt['id'], "props": props})
                
                msg = f"BATCH CREATE: {src['name']} --[{rel_type}]--> {tgt['name']}"
                print(f"      ✨ {msg}")
                stats.created_links.append(msg)

    except Exception as e:
        print(f"   ⚠️ Batch Error: {e}")
        stats.errors.append(str(e))
        # Extra sleep on error
        time.sleep(10)

if __name__ == "__main__":
    try:
        run_batch_architect()
    finally:
        stats.save_stats()
        print(f"🎉 Complete. Stats saved to {STATS_FILE}")
