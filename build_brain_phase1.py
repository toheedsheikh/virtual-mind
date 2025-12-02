import json
import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
import sys
from collections import defaultdict

# --- LIBRARIES ---
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- 1. CONFIGURATION ---
load_dotenv()

# Check for API Keys
if not os.getenv("GOOGLE_API_KEY"):
    print("❌ Error: GOOGLE_API_KEY not found in .env")
    sys.exit(1)
if not os.getenv("NEO4J_URI"):
    print("❌ Error: NEO4J credentials not found in .env")
    sys.exit(1)

# Initialize Neo4j and Google Embeddings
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

# --- 2. THE 42-PREFIX ONTOLOGY MAP ---
# This maps your specific ID prefixes to Graph Labels
APPLE_NOTES_PREFIX_MAP = {
    # --- TARGETS & AMBITIONS ---
    "gl_sum_": "Goal",       # Summer Goals
    "gl_tech_": "Goal",      # Tech Goals
    "gl_pers_": "Goal",      # Personality Goals
    "vis_": "Vision",        # Vision Manifesto
    "res_": "Resolution",    # New Year/Life Resolutions
    "si_": "FocusArea",      # Self Improvement Areas
    
    # --- ACTIONS & HABITS ---
    "rt_night_": "Routine",  # Night Routine
    "rt_morn_": "Routine",   # Morning Routine
    "rt_day_": "Routine",    # Day/Regular Routine
    "wo_": "Exercise",       # Workout Actions
    "sp_": "Drill",          # Speech Practice
    "beh_": "Habit",         # Micro-Behaviors to adopt
    "m_act_": "Task",        # (Missing) Actionable Items
    "lk_": "Research",       # "Look Up" Tasks
    
    # --- KNOWLEDGE & IDEAS ---
    "idea_": "Idea",         # Business/App Ideas
    "knw_": "Knowledge",     # General Knowledge
    "m_knw_": "Theory",      # (Missing) Theories
    "para_": "Framework",    # Paradigms
    "obs_": "Insight",       # Observations
    "refl_": "Reflection",   # Self-Reflections
    
    # --- SOCIAL ENGINEERING ---
    "ppl_": "Person",        # People Entities
    "inf_": "Influencer",    # Famous People/Mentors
    "soc_res_": "Principle", # Social Research Rules
    "m_soc_": "Rule",        # (Missing) Social Rules
    "fl_": "Script",         # Flirt/Pickup Lines
    "ts_": "Game",           # Teasers/Riddles
    
    # --- MEDIA & RESOURCES ---
    "bk_": "Book",           # Books
    "tw_": "Movie",          # To Watch
    "wd_": "Movie",          # Watched
    "bm_": "Movie",          # Business Movies
    "lnk_": "Link",          # URL Resources
    
    # --- WISDOM & QUOTES ---
    "qt_orphan_": "Quote",   # Quotes
    "m_qt_": "Quote",        # Missing Quotes
    "idm_orphan_": "Idiom",  # Idioms
    "mot_orphan_": "Quote",  # Motivation
    "m_mot_": "Quote",       # Missing Motivation
    "jk_": "Joke",           # Jokes
    
    # --- BIOLOGY & LOGISTICS ---
    "wt_": "Metric",         # Weight/Body Measurements
    "m_phy_": "Metric",      # Physical Attributes
    "rcp_": "Recipe",        # Recipes
    "food_": "Ingredient",   # Food Items
    "shop_": "Brand",        # Shopping Stores
    "alt_": "Strategy"       # Alternatives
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

def get_embedding(text: str) -> List[float]:
    """Generates vector with rate limit handling"""
    try:
        time.sleep(0.05) # Tiny pause to be nice to the API
        return embeddings.embed_query(text)
    except Exception as e:
        print(f"⚠️ Embedding failed for: {text[:15]}... Error: {e}")
        return []

def get_label_from_id(node_id: str) -> str:
    """Determines the specific Ontology Label based on ID prefix"""
    # Sort prefixes by length to ensure 'gl_sum_' is matched before 'gl_'
    sorted_prefixes = sorted(APPLE_NOTES_PREFIX_MAP.keys(), key=len, reverse=True)
    for prefix in sorted_prefixes:
        if node_id.startswith(prefix):
            return APPLE_NOTES_PREFIX_MAP[prefix]
    return "Note" # Fallback label

# --- 4. CORE INGESTION LOGIC ---

def ingest_apple_notes(file_path: str):
    print(f"🚀 Starting Ingestion of {file_path}...")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ File not found: {file_path}")
        return

    # A. Create the Ego Node ("Me")
    print("👤 Creating Ego Node...")
    graph.query("""
    MERGE (u:Entity {id: "USER_ME"})
    SET u.name = "Me", u.type = "Self", u.text = "The User"
    """)
    stats.log_node("Entity")

    # B. Process Nodes
    total = len(data)
    for i, item in enumerate(data):
        node_id = item.get('id')
        raw_text = item.get('raw_text', "")
        
        if not node_id:
            stats.log_fail()
            continue
        
        # 1. Determine Label using our Ontology Map
        specific_label = get_label_from_id(node_id)
        
        # 2. Generate Vector
        vector = get_embedding(raw_text)
        
        if (i+1) % 10 == 0: print(f"   Processed {i+1}/{total} nodes...")

        # 3. Create Node Query
        # We add the Specific Label (e.g. :Goal) AND the Generic Label (e.g. :Concept) AND :Node
        primary_label = item.get('primary_label', 'Concept')
        
        try:
            query = f"""
            MERGE (n:`{specific_label}` {{id: $id}})
            SET n:`{primary_label}`, n:Node,
                n.text = $text,
                n.embedding = $vector,
                n += $props
            """
            graph.query(query, params={
                "id": node_id,
                "text": raw_text,
                "vector": vector,
                "props": item.get('properties', {})
            })
            stats.log_node(specific_label)
        except Exception as e:
            print(f"❌ Error creating node {node_id}: {e}")
            stats.log_fail()
            continue

        # 4. Create Semantic Hubs (Context/Topic)
        props = item.get('properties', {})
        
        # Context Linking (e.g. "Health", "Social")
        if 'context' in props:
            ctx_name = props['context']
            graph.query("""
            MATCH (n {id: $id})
            MERGE (c:Context {name: $ctx})
            MERGE (n)-[:HAS_CONTEXT]->(c)
            """, params={"id": node_id, "ctx": ctx_name})
            stats.log_relationship(1)

        # Topic Linking (e.g. "Philosophy", "Coding")
        if 'topic' in props:
            topic_name = props['topic']
            graph.query("""
            MATCH (n {id: $id})
            MERGE (t:Topic {name: $topic})
            MERGE (n)-[:ABOUT]->(t)
            """, params={"id": node_id, "topic": topic_name})
            stats.log_relationship(1)

        # Author/Person Linking (e.g. "Nietzsche")
        if 'author' in props:
            author_name = props['author']
            graph.query("""
            MATCH (n {id: $id})
            MERGE (p:Person {name: $author})
            MERGE (n)-[:AUTHORED_BY]->(p)
            """, params={"id": node_id, "author": author_name})
            stats.log_relationship(1)

    print("✅ Nodes Ingested.")

# --- 5. INTELLIGENT LINKING (Post-Processing) ---

def create_vector_index():
    print("🧠 Creating/Refreshing Vector Index...")
    try:
        # Create index on the generic :Node label
        graph.query("""
        CREATE VECTOR INDEX `vector_index` IF NOT EXISTS
        FOR (n:Node) ON (n.embedding)
        OPTIONS {indexConfig: {
          `vector.dimensions`: 768,
          `vector.similarity_function`: 'cosine'
        }}
        """)
    except Exception as e:
        print(f"⚠️ Index note: {e}")

def run_semantic_linking():
    """
    Uses Vector Search to connect related concepts within Apple Notes.
    """
    print("🔗 Running Semantic Linking (Connecting Dots)...")
    
    def run_link_query(query, label_desc):
        try:
            result = graph.query(query)
            count = len(result) if result else 0
            print(f"   -> Linked {count} {label_desc}")
            stats.log_relationship(count)
        except Exception as e:
            print(f"⚠️ Error in linking {label_desc}: {e}")
    
    # Example 1: Connect Goals to Routines
    # "Find Routines that are semantically similar to my Goals"
    print("   -> Linking Goals to Routines...")
    q1 = """
    MATCH (g:Goal)
    WHERE g.embedding IS NOT NULL
    CALL db.index.vector.queryNodes('vector_index', 3, g.embedding)
    YIELD node AS candidate, score
    WHERE candidate:Routine AND score > 0.70 AND elementId(g) <> elementId(candidate)
    MERGE (candidate)-[r:IMPLEMENTS]->(g)
    ON CREATE SET r.score = score
    RETURN r
    """
    run_link_query(q1, "Goals -> Routines")

    # Example 2: Connect Recipes to Ingredients
    print("   -> Linking Recipes to Ingredients...")
    q2 = """
    MATCH (r:Recipe)
    WHERE r.embedding IS NOT NULL
    CALL db.index.vector.queryNodes('vector_index', 5, r.embedding)
    YIELD node AS candidate, score
    WHERE candidate:Ingredient AND score > 0.70 AND elementId(r) <> elementId(candidate)
    MERGE (r)-[r2:CONTAINS]->(candidate)
    ON CREATE SET r2.score = score
    RETURN r2
    """
    run_link_query(q2, "Recipes -> Ingredients")
    
    # Example 3: Connect Ideas to Influencers/Books
    print("   -> Linking Ideas to Inspiration...")
    q3 = """
    MATCH (i:Idea)
    WHERE i.embedding IS NOT NULL
    CALL db.index.vector.queryNodes('vector_index', 3, i.embedding)
    YIELD node AS candidate, score
    WHERE (candidate:Influencer OR candidate:Book) AND score > 0.70
    MERGE (i)-[r3:INSPIRED_BY]->(candidate)
    ON CREATE SET r3.score = score
    RETURN r3
    """
    run_link_query(q3, "Ideas -> Inspiration")

    print("✅ Semantic Linking Complete.")

# --- 6. MAIN EXECUTION ---

if __name__ == "__main__":
    # 1. Clear DB (Optional - uncomment to wipe clean)
    # graph.query("MATCH (n) DETACH DELETE n")
    
    # 2. Load Data
    target_file = "apple_notes.json"
    if not os.path.exists(target_file):
        if os.path.exists("apple_notes_golden.json"):
            target_file = "apple_notes_golden.json"
        else:
            print(f"❌ Error: '{target_file}' not found.")
            sys.exit(1)
            
    ingest_apple_notes(target_file)
    
    # 3. Create Index
    create_vector_index()
    
    # 4. Run Intelligent Linking
    # (Wait a moment for index to come online)
    print("⏳ Waiting for index to propagate...")
    time.sleep(5) 
    run_semantic_linking()
    
    stats.print_summary()
    print("🎉 Apple Notes Graph Successfully Built!")
