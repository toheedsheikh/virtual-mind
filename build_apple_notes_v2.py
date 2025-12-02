import json
import os
import time
from collections import defaultdict
from dotenv import load_dotenv
import sys

# --- LIBRARIES ---
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- 1. CONFIGURATION ---
load_dotenv()

if not os.getenv("GOOGLE_API_KEY") or not os.getenv("NEO4J_URI"):
    print("❌ Error: Missing API keys.")
    sys.exit(1)

print("🔌 Connecting to Neo4j...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    print("✅ Connection Successful.")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    sys.exit(1)

# --- 2. MASTER ONTOLOGY (Your 42 Prefixes) ---
APPLE_NOTES_PREFIX_MAP = {
    # TARGETS
    "gl_sum_": "Goal", "gl_tech_": "Goal", "gl_pers_": "Goal",
    "vis_": "Vision", "res_": "Resolution", "si_": "FocusArea",
    # ACTIONS
    "rt_night_": "Routine", "rt_morn_": "Routine", "rt_day_": "Routine",
    "wo_": "Exercise", "sp_": "Drill", "beh_": "Habit",
    "m_act_": "Task", "lk_": "Research",
    # KNOWLEDGE
    "idea_": "Idea", "knw_": "Knowledge", "m_knw_": "Theory",
    "para_": "Framework", "obs_": "Insight", "refl_": "Reflection",
    # SOCIAL
    "ppl_": "Person", "inf_": "Influencer", "soc_res_": "Principle",
    "m_soc_": "Rule", "fl_": "Script", "ts_": "Game",
    # MEDIA
    "bk_": "Book", "tw_": "Movie", "wd_": "Movie", "bm_": "Movie", "lnk_": "Link",
    # WISDOM
    "qt_orphan_": "Quote", "m_qt_": "Quote", "idm_orphan_": "Idiom",
    "mot_orphan_": "Quote", "m_mot_": "Quote", "jk_": "Joke",
    # BIO
    "wt_": "Metric", "m_phy_": "Metric", "rcp_": "Recipe",
    "food_": "Ingredient", "shop_": "Brand", "alt_": "Strategy"
}

# --- STATS TRACKER ---
class IngestionStats:
    def __init__(self):
        self.nodes_created = 0
        self.nodes_failed = 0
        self.labels_count = defaultdict(int)
        self.relationships_created = 0
        self.start_time = time.time()

    def log_node(self, label):
        self.nodes_created += 1
        self.labels_count[label] += 1

    def log_fail(self):
        self.nodes_failed += 1
    
    def log_relationship(self, count=1):
        self.relationships_created += count

    def print_summary(self):
        duration = time.time() - self.start_time
        print("\n📊 --- INGESTION STATS ---")
        print(f"⏱️  Duration: {duration:.2f} seconds")
        print(f"✅ Nodes Created: {self.nodes_created}")
        print(f"❌ Nodes Failed: {self.nodes_failed}")
        print(f"🔗 Relationships Created (approx): {self.relationships_created}")
        print("\n🏷️  Node Breakdown by Label:")
        for label, count in sorted(self.labels_count.items(), key=lambda x: x[1], reverse=True):
            print(f"   - {label}: {count}")
        print("--------------------------")

stats = IngestionStats()

# --- 3. HELPER FUNCTIONS ---

def get_label_from_id(node_id: str) -> str:
    # Sort by length to catch 'gl_sum_' before 'gl_'
    sorted_prefixes = sorted(APPLE_NOTES_PREFIX_MAP.keys(), key=len, reverse=True)
    for prefix in sorted_prefixes:
        if node_id.startswith(prefix):
            return APPLE_NOTES_PREFIX_MAP[prefix]
    return "Note" 

def get_embedding_safe(text: str):
    try:
        time.sleep(0.05) 
        return embeddings.embed_query(text)
    except:
        return []

def enrich_node_props(raw_text, props, prefix):
    """
    Infers missing Contexts based on keywords to ensure hubs connect.
    """
    text_lower = raw_text.lower()
    
    # Force 'Health' Context for body/gym items
    if any(x in text_lower for x in ['gym', 'workout', 'bicep', 'chest', 'face', 'skin', 'medicine']):
        props['context'] = "Health"
    
    # Force 'Social' Context for people/flirt items
    if any(x in text_lower for x in ['flirt', 'joke', 'rizz', 'talk', 'speak']):
        props['context'] = "Social"
        
    # Force 'Tech' Context for coding items
    if any(x in text_lower for x in ['code', 'python', 'react', 'ai', 'ml', 'data']):
        props['context'] = "Tech"

    # Force 'Mindset' Context
    if any(x in text_lower for x in ['vision', 'god', 'stoic', 'mind']):
        props['context'] = "Mindset"

    return props

def await_vector_index():
    print("⏳ Waiting for Vector Index to come online...")
    for i in range(10):
        try:
            # Check if index exists and has nodes
            result = graph.query("SHOW INDEXES YIELD name, state, populationPercent WHERE name = 'vector_index'")
            if result and result[0]['state'] == 'ONLINE' and result[0]['populationPercent'] == 100.0:
                print("✅ Vector Index is READY and populated.")
                return
        except:
            pass
        time.sleep(2)
        print(f"   ...checking index ({i+1}/10)")
    print("⚠️ Warning: Index might not be fully ready. Proceeding anyway.")

# --- 4. MAIN INGESTION ---

def ingest_and_refine(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"🚀 Processing {len(data)} nodes...")
    
    # Create Ego
    graph.query("MERGE (u:Entity {id: 'USER_ME'}) SET u.name='Me', u.type='Self'")
    stats.log_node("Entity")

    # 1. INGESTION LOOP
    for i, item in enumerate(data):
        node_id = item.get('id')
        if not node_id:
            stats.log_fail()
            continue
            
        raw_text = item.get('raw_text', " ")
        
        # Apply Enrichment Fix
        props = item.get('properties', {})
        props = enrich_node_props(raw_text, props, node_id)
        
        label = get_label_from_id(node_id)
        vector = get_embedding_safe(raw_text)
        
        if (i+1) % 50 == 0: print(f"   Ingested {i+1}...")

        # Create Node
        try:
            graph.query(f"""
            MERGE (n:`{label}` {{id: $id}})
            SET n:Node, n.text = $text, n.embedding = $vector, n += $props
            """, params={"id": node_id, "text": raw_text, "vector": vector, "props": props})
            stats.log_node(label)
        except Exception as e:
            print(f"❌ Error creating node {node_id}: {e}")
            stats.log_fail()
            continue

        # Create Context Hubs (The Bridge)
        if 'context' in props:
            graph.query("""
            MATCH (n {id: $id})
            MERGE (c:Context {name: $ctx})
            MERGE (n)-[:HAS_CONTEXT]->(c)
            """, params={"id": node_id, "ctx": props['context']})
            stats.log_relationship(1)

    # 2. CREATE INDEX
    print("🧠 Building Vector Index...")
    graph.query("""
    CREATE VECTOR INDEX `vector_index` IF NOT EXISTS
    FOR (n:Node) ON (n.embedding)
    OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}
    """)
    
    # 3. WAIT FOR INDEX (Critical Fix)
    await_vector_index()

    # 4. RUN STRUCTURAL LINKING (Context Triangulation)
    print("🏗️  Triangulating Contexts...")
    query_struct = """
    MATCH (a)-[:HAS_CONTEXT]->(c:Context)<-[:HAS_CONTEXT]-(b)
    WHERE elementId(a) < elementId(b)  // Avoid double counting
    MERGE (a)-[:SHARED_CONTEXT]->(b)
    RETURN count(*) as count
    """
    res = graph.query(query_struct)
    count = res[0]['count'] if res else 0
    print(f"   -> Created {count} Shared Context Links.")
    stats.log_relationship(count)
    
    # 5. RUN VECTOR LINKING (The "Fuzzy" Logic)
    print("🔗 Running Semantic Scan (Threshold 0.70)...")
    # We scan for ANY semantic connection, not just Goal->Routine
    query_vector = """
    MATCH (n:Node)
    WHERE n.embedding IS NOT NULL
    CALL db.index.vector.queryNodes('vector_index', 3, n.embedding)
    YIELD node AS candidate, score
    WHERE score > 0.70 AND elementId(n) <> elementId(candidate)
    MERGE (n)-[r:RELATED_TO]->(candidate)
    ON CREATE SET r.score = score
    RETURN count(*) as count
    """
    res_vec = graph.query(query_vector)
    count_vec = res_vec[0]['count'] if res_vec else 0
    print(f"   -> Created {count_vec} Semantic Links.")
    stats.log_relationship(count_vec)

    stats.print_summary()
    print("🎉 Graph Optimization Complete.")

if __name__ == "__main__":
    # Ensure you are using the correct file
    FILE_NAME = "apple_notes.json" 
    
    if os.path.exists(FILE_NAME):
        ingest_and_refine(FILE_NAME)
    else:
        print(f"❌ File {FILE_NAME} not found.")
