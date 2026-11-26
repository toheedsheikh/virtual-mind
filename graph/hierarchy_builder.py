# Creates the five top-level domains (Health, Wealth, Wisdom, Social, Life) and hangs the 
# existing nodes under them. Writes a log to refactor_history.md.

import os
import datetime
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

# --- CONFIGURATION ---
load_dotenv()

LOG_FILE = "refactor_history.md"

# Initialize Log File
with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write(f"# Graph Refactoring History\n**Date:** {datetime.datetime.now()}\n\n")

def log(message):
    """Log message to console and file."""
    print(message)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")

if not os.getenv("GOOGLE_API_KEY") or not os.getenv("NEO4J_URI"):
    log("Error: Missing API keys.")
    exit(1)

log("Connecting to Neo4j...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    log("Connected.")
except Exception as e:
    log(f"Connection Failed: {e}")
    exit(1)

def run_query(query, description="Executing Query"):
    log(f"\n### {description}")
    log(f"```cypher\n{query.strip()}\n```")
    try:
        graph.query(query)
        log("**Success**")
    except Exception as e:
        log(f"**Error**: {e}")

log("\n# STARTING HIERARCHY REFACTORING...")

# ==========================================================
# PHASE 1: CREATE MASTER DOMAINS (The Top Layer)
# ==========================================================
log("\n## 1 Building Master Domains...")
domains = ["HEALTH", "WEALTH", "WISDOM", "SOCIAL", "LIFE"]
for d in domains:
    run_query(f"MERGE (d:Domain {{name: '{d}'}})", f"Create Domain: {d}")

# ==========================================================
# PHASE 2: MAP CONTEXTS & SECTIONS TO DOMAINS
# This hangs your existing clusters under the new Masters
# ==========================================================
log("\n## 2 Linking Areas to Domains...")

# 1. HEALTH MAPPING
health_items = ["Diet", "Body", "Gym", "Workout", "Looksmaxing", "Face Analysis", "Face Structure", "Appearance/Character"]
run_query(f"""
MATCH (d:Domain {{name: 'HEALTH'}})
MATCH (n) WHERE (n:Context OR n:Section) AND n.name IN {health_items}
MERGE (n)-[:PART_OF_DOMAIN]->(d)
""", "Map Health Items")

# 2. WEALTH MAPPING
wealth_items = ["Career", "Money", "Work", "Major Project", "Business Learning", "Management", "Productivity", "Coding", "College"]
run_query(f"""
MATCH (d:Domain {{name: 'WEALTH'}})
MATCH (n) WHERE (n:Context OR n:Section) AND n.name IN {wealth_items}
MERGE (n)-[:PART_OF_DOMAIN]->(d)
""", "Map Wealth Items")

# 3. SOCIAL MAPPING
social_items = ["Social", "Social Skills", "Social Dynamics", "Social Circle", "Charisma", "Flirting", "Speaking", "Speaking Practice", "Voice Messages", "Can Call"]
run_query(f"""
MATCH (d:Domain {{name: 'SOCIAL'}})
MATCH (n) WHERE (n:Context OR n:Section) AND n.name IN {social_items}
MERGE (n)-[:PART_OF_DOMAIN]->(d)
""", "Map Social Items")

# 4. WISDOM MAPPING
wisdom_items = ["Mindset", "Ideas", "Anti-Procrastination", "Aesthetic/Inspiration", "Inspiration/Vibe", "Knowledge"]
run_query(f"""
MATCH (d:Domain {{name: 'WISDOM'}})
MATCH (n) WHERE (n:Context OR n:Section) AND n.name IN {wisdom_items}
MERGE (n)-[:PART_OF_DOMAIN]->(d)
""", "Map Wisdom Items")

# 5. LIFE MAPPING
life_items = ["Wardrobe", "Shopping", "Movies", "Buy", "Social Media", "Classroom", "Summer Break"]
run_query(f"""
MATCH (d:Domain {{name: 'LIFE'}})
MATCH (n) WHERE (n:Context OR n:Section) AND n.name IN {life_items}
MERGE (n)-[:PART_OF_DOMAIN]->(d)
""", "Map Life Items")

# ==========================================================
# PHASE 3: MERGE SYNONYMS (The "Overwrite" Fix)
# Logic: Merge TickTick Sections into Apple Notes Contexts.
# Critical: We keep the Embedding/ID of the Context to prevent errors.
# ==========================================================
log("\n## 3 Merging Duplicate Clusters (Vector Safe)...")

# Pairs to merge (Section Name, Context Name)
merge_pairs = [
    ("Diet", "Diet"),
    ("Body", "Body"),
    ("College", "College"),
    ("Social", "Social"),
    ("Shopping", "Shopping"), 
]

for sec_name, ctx_name in merge_pairs:
    log(f"   -> Merging Section '{sec_name}' into Context '{ctx_name}'...")
    
    # We use APOC to merge. 
    # 'overwrite' ensures we keep the single best vector from the Context node.
    run_query(f"""
    MATCH (s:Section {{name: '{sec_name}'}}), (c:Context {{name: '{ctx_name}'}})
    CALL apoc.refactor.mergeNodes([c, s], {{
        properties: {{
            embedding: 'overwrite',  // Keep the Context's vector
            id: 'overwrite',         // Keep the Context's ID
            name: 'overwrite',       // Keep the Context's Name
            description: 'combine',  // Merge text descriptions if any
            status: 'combine'        // Merge statuses if any
        }},
        mergeRels: true
    }})
    YIELD node
    SET node:Area, node:Context, node:Section
    """, f"Merge {sec_name} -> {ctx_name}")

# ==========================================================
# PHASE 4: CLEAN UP "SOURCE" NODES
# Logic: Convert generic "Source" nodes into functional "Collections"
# ==========================================================
log("\n## 4 Organizing Leaf Nodes...")

# 1. Rename Source -> Collection
run_query("MATCH (n:Source) SET n:Collection REMOVE n:Source", "Rename Source -> Collection")

# 2. Hard-wire specific collections to their new homes (Examples)
# Diet Area
run_query("""
MATCH (c:Collection {name: 'Recipe'}), (a:Area {name: 'Diet'})
MERGE (c)-[:BELONGS_TO]->(a)
""", "Link Recipe -> Diet")

run_query("""
MATCH (c:Collection {name: 'Ingredient'}), (a:Area {name: 'Diet'})
MERGE (c)-[:BELONGS_TO]->(a)
""", "Link Ingredient -> Diet")

# Body Area
run_query("""
MATCH (c:Collection {name: 'Exercise'}), (a:Area {name: 'Body'})
MERGE (c)-[:BELONGS_TO]->(a)
""", "Link Exercise -> Body")

run_query("""
MATCH (c:Collection {name: 'Workout'}), (a:Area {name: 'Body'})
MERGE (c)-[:BELONGS_TO]->(a)
""", "Link Workout -> Body")

# Wisdom Domain
run_query("""
MATCH (c:Collection {name: 'Book'}), (a:Domain {name: 'WISDOM'})
MERGE (c)-[:BELONGS_TO]->(a)
""", "Link Book -> WISDOM")

log("\n# Hierarchy Rebuilt. Your brain is now structured.")
