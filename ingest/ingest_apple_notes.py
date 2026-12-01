# Loads the notes JSON into Neo4j. The note prefix (act/, cpt/, ...) decides the node 
# label, each note gets a Source node, and shared contexts become hub nodes. Embeddings 
# come from Gemini.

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
    print("Error: Missing API keys.")
    sys.exit(1)

print("Connecting to Neo4j...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", output_dimensionality=768)
    print("Connected.")
except Exception as e:
    print(f"Connection Failed: {e}")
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
        print("\n--- INGESTION STATS ---")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Nodes Created: {self.nodes_created}")
        print(f"Nodes Failed: {self.nodes_failed}")
        print(f"Relationships Created (approx): {self.relationships_created}")
        print("\n Node Breakdown by Label:")
        for label, count in sorted(self.labels_count.items(), key=lambda x: x[1], reverse=True):
            print(f"   - {label}: {count}")
        print("--------------------------")

stats = IngestionStats()

# --- 1. THE ADVANCED ONTOLOGY MAP ---
PREFIX_CONFIG = {
    # ==============================================================================
    # 1. ACTION LAYER (Things you DO)
    # Includes: Goals, Routines, Habits, Tasks, Drills
    # ==============================================================================
    "gl_sum_": {
        "primary_label": "Action", "secondary_label": "Goal",
        "properties": {"domain": "Summer", "status": "Active", "priority": "High"},
        "embedding_template": "A goal to achieve during summer break: {text}"
    },
    "gl_tech_": {
        "primary_label": "Action", "secondary_label": "Goal",
        "properties": {"domain": "Tech", "status": "Active"},
        "embedding_template": "A technical learning goal to master: {text}"
    },
    "gl_pers_": {
        "primary_label": "Action", "secondary_label": "Goal",
        "properties": {"domain": "Personality", "status": "Active"},
        "embedding_template": "A self-improvement goal for personality development: {text}"
    },
    "res_": {
        "primary_label": "Action", "secondary_label": "Resolution",
        "properties": {"timeframe": "Yearly", "commitment": "High"},
        "embedding_template": "A personal resolution and promise to myself: {text}"
    },
    "rt_night_": {
        "primary_label": "Action", "secondary_label": "Routine",
        "properties": {"time_of_day": "Night", "frequency": "Daily", "type": "Self-Care"},
        "embedding_template": "A step in my nightly routine: {text}"
    },
    "rt_morn_": {
        "primary_label": "Action", "secondary_label": "Routine",
        "properties": {"time_of_day": "Morning", "frequency": "Daily", "type": "Activation"},
        "embedding_template": "A step in my morning routine: {text}"
    },
    "rt_day_": {
        "primary_label": "Action", "secondary_label": "Routine",
        "properties": {"frequency": "Regularly", "type": "Habit"},
        "embedding_template": "A daily habit or behavior to maintain: {text}"
    },
    "wo_": {
        "primary_label": "Action", "secondary_label": "Exercise",
        "properties": {"context": "Gym", "type": "Physical"},
        "embedding_template": "A gym exercise or workout movement: {text}"
    },
    "sp_": {
        "primary_label": "Action", "secondary_label": "Drill",
        "properties": {"context": "Speaking", "type": "Skill Practice"},
        "embedding_template": "A vocal drill or word for speech practice: {text}"
    },
    "beh_": {
        "primary_label": "Action", "secondary_label": "Habit",
        "properties": {"type": "Micro-Behavior", "status": "To Adopt"},
        "embedding_template": "A specific behavioral rule to follow: {text}"
    },
    "m_act_": {
        "primary_label": "Action", "secondary_label": "Task",
        "properties": {"status": "Pending", "type": "Misc"},
        "embedding_template": "A task or action item to complete: {text}"
    },
    "lk_": {
        "primary_label": "Action", "secondary_label": "Research",
        "properties": {"status": "To Research", "type": "Information Gathering"},
        "embedding_template": "A topic or item to look up and research later: {text}"
    },

    # ==============================================================================
    # 2. CONCEPT LAYER (Things you THINK)
    # Includes: Ideas, Visions, Knowledge, Insights, Strategies
    # ==============================================================================
    "vis_": {
        "primary_label": "Concept", "secondary_label": "Vision",
        "properties": {"sentiment": "Empowering", "type": "Identity"},
        "embedding_template": "A core affirmation of my future identity: {text}"
    },
    "idea_": {
        "primary_label": "Concept", "secondary_label": "Idea",
        "properties": {"status": "Raw", "potential": "High", "type": "Business"},
        "embedding_template": "A potential business idea or project concept: {text}"
    },
    "knw_": {
        "primary_label": "Concept", "secondary_label": "Knowledge",
        "properties": {"type": "Fact", "validity": "Permanent"},
        "embedding_template": "A general fact or piece of knowledge: {text}"
    },
    "m_knw_": {
        "primary_label": "Concept", "secondary_label": "Theory",
        "properties": {"type": "Academic", "context": "Management"},
        "embedding_template": "A theoretical concept or management principle: {text}"
    },
    "para_": {
        "primary_label": "Concept", "secondary_label": "Framework",
        "properties": {"type": "Mental Model", "context": "Life Balance"},
        "embedding_template": "A paradigm or mental framework for viewing life: {text}"
    },
    "obs_": {
        "primary_label": "Concept", "secondary_label": "Insight",
        "properties": {"type": "Journaling", "sentiment": "Critical"},
        "embedding_template": "A personal observation or insight about the world: {text}"
    },
    "refl_": {
        "primary_label": "Concept", "secondary_label": "Reflection",
        "properties": {"type": "Self-Analysis", "context": "Appearance/Character"},
        "embedding_template": "A self-reflection on my traits or appearance: {text}"
    },
    "si_": {
        "primary_label": "Concept", "secondary_label": "FocusArea",
        "properties": {"status": "To Improve", "type": "Attribute"},
        "embedding_template": "A specific area of self-improvement to focus on: {text}"
    },
    "soc_res_": {
        "primary_label": "Concept", "secondary_label": "Principle",
        "properties": {"context": "Social Dynamics", "type": "Rule"},
        "embedding_template": "A fundamental principle of social interaction: {text}"
    },
    "m_soc_": {
        "primary_label": "Concept", "secondary_label": "Rule",
        "properties": {"context": "Social Skills", "type": "Guideline"},
        "embedding_template": "A rule for behaving in social situations: {text}"
    },
    "alt_": {
        "primary_label": "Concept", "secondary_label": "Strategy",
        "properties": {"type": "Optimization", "context": "Productivity"},
        "embedding_template": "A strategy to replace a bad habit with a good one: {text}"
    },
    "qt_orphan_": {
        "primary_label": "Concept", "secondary_label": "Quote",
        "properties": {"type": "Wisdom", "source": "External"},
        "embedding_template": "A philosophical quote to remember: {text}"
    },
    "qt_me_": {
        "primary_label": "Concept", "secondary_label": "Quote",
        "properties": {"type": "Quote", "source": "Me"},
        "embedding_template": "A line I wrote to myself for hard days: {text}"
    },
    "m_qt_": {
        "primary_label": "Concept", "secondary_label": "Quote",
        "properties": {"type": "Wisdom", "source": "External"},
        "embedding_template": "A famous quote or saying: {text}"
    },
    "idm_orphan_": {
        "primary_label": "Concept", "secondary_label": "Idiom",
        "properties": {"language": "Mixed", "type": "Metaphor"},
        "embedding_template": "An idiom or proverb expressing a life lesson: {text}"
    },
    "mot_orphan_": {
        "primary_label": "Concept", "secondary_label": "Motivation",
        "properties": {"sentiment": "High Energy", "type": "Drive"},
        "embedding_template": "A motivational statement to drive action: {text}"
    },
    "mot_me_": {
        "primary_label": "Concept", "secondary_label": "Motivation",
        "properties": {"sentiment": "Motivational", "type": "Motivation"},
        "embedding_template": "My own reason for keeping going when it gets hard: {text}"
    },
    "m_mot_": {
        "primary_label": "Concept", "secondary_label": "Motivation",
        "properties": {"sentiment": "Inspiring", "type": "Drive"},
        "embedding_template": "A motivational line to inspire hard work: {text}"
    },

    # ==============================================================================
    # 3. RESOURCE LAYER (Things you CONSUME/USE)
    # Includes: Books, Movies, Recipes, Scripts, Links
    # ==============================================================================
    "bk_": {
        "primary_label": "Resource", "secondary_label": "Book",
        "properties": {"status": "To Read/Read", "medium": "Text"},
        "embedding_template": "A book title regarding self-help or psychology: {text}"
    },
    "tw_": {
        "primary_label": "Resource", "secondary_label": "Watchlist",
        "properties": {"status": "To Watch", "medium": "Video"},
        "embedding_template": "A movie or show in my watchlist: {text}"
    },
    "wd_": {
        "primary_label": "Resource", "secondary_label": "Watched",
        "properties": {"status": "Completed", "medium": "Video"},
        "embedding_template": "A movie or show I have already watched: {text}"
    },
    "bm_": {
        "primary_label": "Resource", "secondary_label": "Movie",
        "properties": {"genre": "Business", "status": "Recommended"},
        "embedding_template": "A business-themed movie or documentary: {text}"
    },
    "rcp_": {
        "primary_label": "Resource", "secondary_label": "Recipe",
        "properties": {"type": "Cooking", "cuisine": "Indian/General"},
        "embedding_template": "A cooking recipe for a meal: {text}"
    },
    "fl_": {
        "primary_label": "Resource", "secondary_label": "Script",
        "properties": {"context": "Flirting", "type": "Line"},
        "embedding_template": "A pickup line or flirtatious script for conversation: {text}"
    },
    "jk_": {
        "primary_label": "Resource", "secondary_label": "Joke",
        "properties": {"type": "Humor", "tone": "Casual"},
        "embedding_template": "A joke or humorous line: {text}"
    },
    "ts_": {
        "primary_label": "Resource", "secondary_label": "Game",
        "properties": {"type": "Riddle/Teaser", "context": "Social"},
        "embedding_template": "A riddle, brain teaser, or social game: {text}"
    },
    "lnk_": {
        "primary_label": "Resource", "secondary_label": "Link",
        "properties": {"type": "URL", "status": "Reference"},
        "embedding_template": "A web link or resource for learning: {text}"
    },

    # ==============================================================================
    # 4. ENTITY LAYER (People, Objects, Ingredients)
    # Includes: People, Influencers, Brands, Ingredients
    # ==============================================================================
    "ppl_": {
        "primary_label": "Entity", "secondary_label": "Person",
        "properties": {"type": "Contact", "context": "Social Circle"},
        "embedding_template": "A person I know or interact with: {text}"
    },
    "inf_": {
        "primary_label": "Entity", "secondary_label": "Influencer",
        "properties": {"type": "Public Figure", "role": "Mentor"},
        "embedding_template": "A famous influencer or mentor I learn from: {text}"
    },
    "shop_": {
        "primary_label": "Entity", "secondary_label": "Brand",
        "properties": {"type": "Store", "context": "Shopping"},
        "embedding_template": "A shopping brand or store name: {text}"
    },
    "food_": {
        "primary_label": "Entity", "secondary_label": "Ingredient",
        "properties": {"type": "Food", "context": "Diet"},
        "embedding_template": "A food ingredient or grocery item: {text}"
    },

    # ==============================================================================
    # 5. EVENT LAYER (Time-series, Metrics)
    # Includes: Weight Logs, Biometrics
    # ==============================================================================
    "wt_": {
        "primary_label": "Event", "secondary_label": "Metric",
        "properties": {"type": "Weight Log", "unit": "kg"},
        "embedding_template": "A log entry of my body weight: {text}"
    },
    "m_phy_": {
        "primary_label": "Event", "secondary_label": "Metric",
        "properties": {"type": "Measurement", "context": "Body"},
        "embedding_template": "A physical measurement of my body: {text}"
    }
}

def get_config_for_id(node_id):
    # Sort by length descending so 'gl_sum_' matches before 'gl_'
    sorted_prefixes = sorted(PREFIX_CONFIG.keys(), key=len, reverse=True)
    
    for prefix in sorted_prefixes:
        if node_id.startswith(prefix):
            return PREFIX_CONFIG[prefix], prefix
    return None, None

def ingest_final_graph(file_path):
    print("Wiping database for a clean start...")
    graph.query("MATCH (n) DETACH DELETE n")
    
    # Create Ego Node
    print("Creating the node that stands for you...")
    graph.query("MERGE (u:Entity {id: 'USER_ME'}) SET u.name=$name, u.type='Self'", {'name': os.getenv('OWNER_NAME', 'Me')})
    stats.log_node("Entity")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    print(f"Ingesting {len(data)} nodes...")
    
    # 1. Create Source Nodes (The Parents)
    print(" Creating Source Hubs...")
    created_sources = set()
    for prefix, config in PREFIX_CONFIG.items():
        # Only create source if it appears in data? Or pre-create all?
        # Let's pre-create all defined sources so they exist even if empty
        source_id = prefix.rstrip('_') # e.g. "gl_sum"
        if source_id not in created_sources:
            label = config['secondary_label'] # e.g. "Goal"
            desc = f"Collection of {label}s"
            
            # Create Source Node with rich metadata
            # We use the Secondary Label as the Name (e.g. "Goal") as requested?
            # "use secondary label as their name" -> name="Goal"
            # But we have multiple Goals (gl_sum, gl_tech). 
            # Maybe name="Summer Goal"? 
            # The prompt says: "use secondary label as their name". 
            # If I name them ALL "Goal", they might merge or be confusing.
            # But I will follow instructions. 
            # Wait, "gl_sum_" -> secondary_label="Goal". "gl_tech_" -> secondary_label="Goal".
            # If I make a node with id="gl_sum" and name="Goal", and another id="gl_tech" and name="Goal".
            # That's fine, they are distinct nodes.
            
            # Generate embedding for the description/template
            # "embedding_template": "A goal to achieve during summer break: {text}"
            # For the SOURCE node, we can embed the generic template or description.
            embed_text = config['embedding_template'].replace("{text}", "").strip()
            try:
                time.sleep(0.02)
                vector = embeddings.embed_query(embed_text)
            except:
                vector = []

            graph.query(f"""
            MERGE (s:Source {{id: $id}})
            SET s.name = $name,
                s.primary_label = $primary,
                s.secondary_label = $secondary,
                s.description = $desc,
                s.embedding = $vector,
                s += $props,
                s:Node
            """, params={
                "id": source_id,
                "name": label, # Using secondary label as name
                "primary": config['primary_label'],
                "secondary": config['secondary_label'],
                "desc": desc,
                "vector": vector,
                "props": config['properties']
            })
            created_sources.add(source_id)
            stats.log_node("Source")

    # 2. Ingest Item Nodes
    for i, item in enumerate(data):
        node_id = item.get('id')
        raw_text = item.get('raw_text', " ")
        existing_props = item.get('properties', {})
        
        # Get Config
        config, prefix = get_config_for_id(node_id)
        
        if not config:
            # Fallback for unknown items
            label = "Note"
            vector = []
            try:
                time.sleep(0.02)
                vector = embeddings.embed_query(raw_text)
            except: pass
            
            graph.query(f"""
            MERGE (n:Note {{id: $id}})
            SET n.name = $name, n.full_text = $text, n.embedding = $vector, n:Node
            """, params={"id": node_id, "name": raw_text[:30], "text": raw_text, "vector": vector})
            stats.log_node("Note")
            continue

        # Prepare Properties
        # Merge config properties with item properties (item props overwrite config if conflict)
        final_props = config['properties'].copy()
        final_props.update(existing_props)
        
        # Labels
        primary_label = config['primary_label']
        secondary_label = config['secondary_label']
        
        # Embedding
        # Use the template
        embed_text = config['embedding_template'].format(text=raw_text)
        try:
            time.sleep(0.02)
            vector = embeddings.embed_query(embed_text)
        except:
            vector = []
            
        # Display Name
        display_name = raw_text
        if len(raw_text) > 40:
            display_name = raw_text[:37] + "..."

        if (i+1) % 50 == 0: print(f"   Processed {i+1} nodes...")

        # Create Node
        # We add Primary, Secondary, and Node labels
        graph.query(f"""
        MERGE (n:`{secondary_label}` {{id: $id}})
        SET n:`{primary_label}`, n:Node,
            n.name = $name,
            n.full_text = $text,
            n.embedding = $vector,
            n += $props
        """, params={
            "id": node_id,
            "name": display_name,
            "text": raw_text,
            "vector": vector,
            "props": final_props
        })
        stats.log_node(secondary_label)
        
        # Link to Source Parent
        source_id = prefix.rstrip('_')
        graph.query("""
        MATCH (s:Source {id: $sid}), (n {id: $nid})
        MERGE (s)-[:CONTAINS]->(n)
        """, params={"sid": source_id, "nid": node_id})
        stats.log_relationship(1)

    # --- C. CONTEXT CLUSTERING ---
    print("Linking Context Hubs...")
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
    print("Done! Open Neo4j and check the 'name' property.")

if __name__ == "__main__":
    # Robust file selection
    # your own export goes in data/private (gitignored), otherwise use the sample
    target_file = "data/private/apple_notes.json"
    if not os.path.exists(target_file):
        target_file = "data/sample/apple_notes.json"
    
    if os.path.exists(target_file):
        ingest_final_graph(target_file)
    else:
        print(f"Error: '{target_file}' not found.")
