# Stamps each node with its origin (TickTick or Apple Notes) and maps the leftover labels
# onto the five core ones (Action, Concept, Resource, Entity, Event).

import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

print("Connecting to Brain for Final Label Standardization...")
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

def run_query(query):
    graph.query(query)

print(" Starting Label Normalization (v3)...")

# =========================================================
# 1. PROVENANCE TRACKING (Tag & Strip)
# =========================================================
print("   -> Stamping 'origin' property...")

# A. TickTick
run_query("""
MATCH (n) 
WHERE n:TickTick OR n:TickTickChild OR n:ActionLayer
SET n.origin = 'TickTick'
""")

# B. Apple Notes
run_query("""
MATCH (n:Node)
WHERE n.origin IS NULL 
  AND NOT n:Domain AND NOT n:Area AND NOT n:Section AND NOT n:Context
SET n.origin = 'Apple Notes'
""")

# =========================================================
# 2. APPLY CORE 5 LABELS (Extended Mappings)
# =========================================================
print("   -> Enforcing Core 5 Ontology on specific labels...")

# ACTION Layer (Doing)
# Added: Activity, Meal, Research
run_query("""
MATCH (n) 
WHERE n:Task OR n:Project OR n:Routine OR n:Habit OR n:Exercise 
   OR n:Drill OR n:Errand OR n:Shopping OR n:Activity OR n:Meal OR n:Research
SET n:Action
""")

# CONCEPT Layer (Thinking)
# Added: Technology, Nutritional Information, Guideline, Idiom, Quantity, Time
run_query("""
MATCH (n) 
WHERE n:Idea OR n:Goal OR n:Vision OR n:Insight OR n:Framework 
   OR n:Principle OR n:Rule OR n:Strategy OR n:Theory OR n:Quote 
   OR n:Motivation OR n:Technology OR n:NutritionalInformation 
   OR n:Guideline OR n:Idiom OR n:Quantity OR n:Time
SET n:Concept
""")

# RESOURCE Layer (Consuming)
run_query("""
MATCH (n) 
WHERE n:Book OR n:Movie OR n:Recipe OR n:Script OR n:Game 
   OR n:Link OR n:Watchlist OR n:Watched
SET n:Resource
""")

# ENTITY Layer (Objects)
# Added: Tool
run_query("""
MATCH (n) 
WHERE n:Person OR n:Influencer OR n:Brand OR n:Ingredient 
   OR n:Food OR n:Item OR n:Product OR n:Tool
SET n:Entity
""")

# EVENT Layer (Data)
run_query("""
MATCH (n) 
WHERE n:Metric OR n:Weight
SET n:Event
""")

# =========================================================
# 3. HEURISTIC CLASSIFIER (Fixing the 34 Generic 'Node' items)
# Logic: If it has no Core Label, guess based on properties.
# =========================================================
print("   -> Auto-classifying generic nodes...")

# If it has 'priority' or 'status' -> It's an Action
run_query("""
MATCH (n:Node)
WHERE NOT (n:Action OR n:Concept OR n:Resource OR n:Entity OR n:Event OR n:Domain OR n:Area)
  AND (n.priority IS NOT NULL OR n.status IS NOT NULL)
SET n:Action
""")

# If it has 'url' -> It's a Resource
run_query("""
MATCH (n:Node)
WHERE NOT (n:Action OR n:Concept OR n:Resource OR n:Entity OR n:Event OR n:Domain OR n:Area)
  AND n.url IS NOT NULL
SET n:Resource
""")

# If it has 'sentiment' -> It's a Concept
run_query("""
MATCH (n:Node)
WHERE NOT (n:Action OR n:Concept OR n:Resource OR n:Entity OR n:Event OR n:Domain OR n:Area)
  AND n.sentiment IS NOT NULL
SET n:Concept
""")

# =========================================================
# 4. HIERARCHY & CLEANUP
# =========================================================
print("   -> Finalizing Structure...")

# Convert Structural Orphans
run_query("MATCH (n:Queue) SET n:Area REMOVE n:Queue")
run_query("MATCH (n:Context) SET n:Area REMOVE n:Context")
run_query("MATCH (n:Section) SET n:Area REMOVE n:Section")

# Remove Noise Labels
run_query("""
MATCH (n)
REMOVE n:TickTickChild, n:TickTick, n:ActionLayer, n:Collection, n:Source,
       n:Technology, n:Activity, n:Meal, n:NutritionalInformation, n:Research,
       n:Quantity, n:Guideline, n:Tool, n:Time
""")

# Ensure everything is a Node
run_query("MATCH (n) WHERE NOT n:Node SET n:Node")

print("Normalization Complete. All 34 mystery nodes should now be classified.")
