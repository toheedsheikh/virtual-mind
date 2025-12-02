import json
import os
import time
from collections import defaultdict
from dotenv import load_dotenv
import sys

# --- LIBRARIES ---
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- CONFIGURATION ---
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
    print("✅ Connected.")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    sys.exit(1)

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

# --- 1. THE COMPLETE ONTOLOGY MAP (All 42 Prefixes) ---
# Maps specific ID prefixes to readable Graph Labels
CATEGORY_MAP = {
    # GOALS & VISION
    "gl_sum_": "Goal",       "gl_tech_": "Goal",      "gl_pers_": "Goal",
    "vis_": "Vision",        "res_": "Resolution",    "si_": "Improvement",
    
    # ROUTINES & ACTIONS
    "rt_night_": "Routine",  "rt_morn_": "Routine",   "rt_day_": "Routine",
    "wo_": "Workout",        "sp_": "Drill",          "beh_": "Habit",
    "m_act_": "Task",        "lk_": "Research",       "alt_": "Strategy",

    # KNOWLEDGE
    "idea_": "Idea",         "knw_": "Knowledge",     "m_knw_": "Theory",
    "para_": "Framework",    "obs_": "Insight",       "refl_": "Reflection",
    
    # SOCIAL
    "ppl_": "Person",        "inf_": "Influencer",    "soc_res_": "Principle",
    "m_soc_": "Rule",        "fl_": "Script",         "ts_": "Game",

    # MEDIA
    "bk_": "Book",           "tw_": "Watchlist",      "wd_": "Watched",
    "bm_": "Movie",          "lnk_": "Link",          "jk_": "Joke",

    # BIOLOGY & LOGISTICS
    "wt_": "Metric",         "m_phy_": "Metric",      "rcp_": "Recipe",
    "food_": "Ingredient",   "shop_": "Store",

    # FRAGMENTS / ORPHANS
    "qt_orphan_": "Quote",   "m_qt_": "Quote",        "idm_orphan_": "Idiom",
    "mot_orphan_": "Motivation", "m_mot_": "Motivation"
}

def get_category_and_name(node_id, raw_text):
    # 1. Determine Label by checking prefixes
    # Sort by length descending so 'gl_sum_' matches before 'gl_'
    sorted_prefixes = sorted(CATEGORY_MAP.keys(), key=len, reverse=True)
    label = "Note" # Default fallback
    
    for prefix in sorted_prefixes:
        if node_id.startswith(prefix):
            label = CATEGORY_MAP[prefix]
            break
    
    # 2. Standardize Name for Visuals
    # Truncate long text for the graph bubble
    display_name = raw_text
    if len(raw_text) > 40:
        display_name = raw_text[:37] + "..."
        
    return label, display_name

def ingest_final_graph(file_path):
    print("🧹 Wiping database for a clean start...")
    graph.query("MATCH (n) DETACH DELETE n")
    
    # Create Ego Node
    print("👤 Creating Ego Node (Toheed)...")
    graph.query("MERGE (u:Entity {id: 'USER_ME'}) SET u.name='Toheed', u.type='Self'")
    stats.log_node("Entity")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print(f"🚀 Ingesting {len(data)} nodes...")
    
    for i, item in enumerate(data):
        node_id = item.get('id')
        raw_text = item.get('raw_text', " ")
        props = item.get('properties', {})
        
        # Determine Label & Name
        label, display_name = get_category_and_name(node_id, raw_text)
        
        # Calculate Embedding (Essential for search later)
        try:
            # Tiny sleep to respect API limits
            time.sleep(0.02)
            vector = embeddings.embed_query(raw_text)
        except:
            vector = []

        if (i+1) % 50 == 0: print(f"   Processed {i+1} nodes...")

        # --- A. CREATE THE NODE ---
        try:
            graph.query(f"""
            MERGE (n:`{label}` {{id: $id}})
            SET n.name = $name,          // For Visuals
                n.full_text = $text,     // For Reading
                n.embedding = $vector,   // For AI Search
                n += $props,             // All other properties
                n:Node                   // Generic tag
            """, params={
                "id": node_id, 
                "name": display_name, 
                "text": raw_text, 
                "vector": vector, 
                "props": props
            })
            stats.log_node(label)
        except Exception as e:
            print(f"❌ Error creating node {node_id}: {e}")
            stats.log_fail()
            continue
        
        # --- B. SOURCE GROUPING (Your Idea) ---
        # Group items by their prefix parent (e.g. all 'gl_sum' items together)
        if "_" in node_id:
            # Logic: 'gl_sum_01' -> parent 'gl_sum'
            # Logic: 'rt_night_01' -> parent 'rt_night'
            parts = node_id.split('_')
            
            # Find where the number starts to split correctly
            # Heuristic: Join everything except the last part (usually the number)
            group_id = "_".join(parts[:-1]) 
            
            # Create a "Source" Hub
            graph.query(f"""
            MERGE (parent:Source {{id: $group_id}})
            ON CREATE SET parent.name = $group_id
            WITH parent
            MATCH (child {{id: $child_id}})
            MERGE (parent)-[:CONTAINS]->(child)
            """, params={"group_id": group_id, "child_id": node_id})
            stats.log_relationship(1)

    # --- C. CONTEXT CLUSTERING (Secondary Layer) ---
    print("🔗 Linking Context Hubs...")
    res = graph.query("""
    MATCH (n:Node)
    WHERE n.context IS NOT NULL
    MERGE (c:Context {name: n.context})
    MERGE (n)-[:IN_CONTEXT]->(c)
    RETURN count(*) as count
    """)
    count = res[0]['count'] if res else 0
    stats.log_relationship(count)

    stats.print_summary()
    print("🎉 Done! Open Neo4j and check the 'name' property.")

if __name__ == "__main__":
    # Robust file selection
    target_file = "apple_notes.json"
    if os.path.exists("apple_notes_golden.json"):
        target_file = "apple_notes_golden.json"
    
    if os.path.exists(target_file):
        ingest_final_graph(target_file)
    else:
        print(f"❌ Error: '{target_file}' not found.")
