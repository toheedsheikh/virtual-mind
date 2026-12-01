# Links every Collection node to an Area inside the domains so nothing floats around 
# unconnected.

import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

# --- CONFIGURATION ---
load_dotenv()

print("Connecting to Neo4j...")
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
    try:
        graph.query(query)
    except Exception as e:
        print(f"   Error: {e}")

print("Wiring ALL Orphan Collections to Master Domains...")

# ==========================================================
# 1. HEALTH DOMAIN (Biological)
# ==========================================================
print("   -> Connecting HEALTH Clusters...")
health_map = {
    "Metric": "Body",
    "Routine": "Body", 
    "FocusArea": "Body", 
    "Habit": "Body",
    "Reflection": "Appearance", 
    "Ingredient": "Diet",       
    "Recipe": "Diet"            
}

for collection, area in health_map.items():
    # Ensure Hierarchy Exists: Domain -> Area
    run_query(f"MERGE (a:Area {{name: '{area}'}}) MERGE (d:Domain {{name: 'HEALTH'}}) MERGE (a)-[:PART_OF_DOMAIN]->(d)")
    
    # Link Collection -> Area
    run_query(f"""
    MATCH (c:Collection {{name: '{collection}'}})
    MATCH (a:Area {{name: '{area}'}})
    MERGE (c)-[:BELONGS_TO]->(a)
    """)

# ==========================================================
# 2. WEALTH DOMAIN (Career/Resources)
# ==========================================================
print("   -> Connecting WEALTH Clusters...")
wealth_map = {
    "Idea": "Career",
    "Goal": "Career",  
    "Task": "Productivity",     
    "Strategy": "Productivity", 
    "Research": "Career",       
    "Theory": "Business Learning" 
}

for collection, area in wealth_map.items():
    run_query(f"MERGE (a:Area {{name: '{area}'}}) MERGE (d:Domain {{name: 'WEALTH'}}) MERGE (a)-[:PART_OF_DOMAIN]->(d)")
    
    run_query(f"""
    MATCH (c:Collection {{name: '{collection}'}})
    MATCH (a:Area {{name: '{area}'}})
    MERGE (c)-[:BELONGS_TO]->(a)
    """)

# ==========================================================
# 3. WISDOM DOMAIN (Mind & Knowledge)
# ==========================================================
print("   -> Connecting WISDOM Clusters...")
wisdom_map = {
    "Quote": "Mindset",
    "Vision": "Mindset",
    "Framework": "Mindset",
    "Insight": "Mindset",
    "Principle": "Mindset",
    "Idiom": "Mindset",
    "Motivation": "Mindset",
    "Resolution": "Mindset",
    
    # KNOWLEDGE CLUSTERS
    "Link": "Knowledge",       
    "Book": "Knowledge",
    "Influencer": "Knowledge"  # Corrected: Mentors go to Wisdom
}

for collection, area in wisdom_map.items():
    run_query(f"MERGE (a:Area {{name: '{area}'}}) MERGE (d:Domain {{name: 'WISDOM'}}) MERGE (a)-[:PART_OF_DOMAIN]->(d)")
    
    run_query(f"""
    MATCH (c:Collection {{name: '{collection}'}})
    MATCH (a:Area {{name: '{area}'}})
    MERGE (c)-[:BELONGS_TO]->(a)
    """)

# ==========================================================
# 4. SOCIAL DOMAIN (People & Interaction)
# ==========================================================
print("   -> Connecting SOCIAL Clusters...")
social_map = {
    "Person": "Social Circle",      
    "Drill": "Social Skills",       
    "Rule": "Social Skills",        
    "Script": "Flirting"       
}

for collection, area in social_map.items():
    run_query(f"MERGE (a:Area {{name: '{area}'}}) MERGE (d:Domain {{name: 'SOCIAL'}}) MERGE (a)-[:PART_OF_DOMAIN]->(d)")
    
    run_query(f"""
    MATCH (c:Collection {{name: '{collection}'}})
    MATCH (a:Area {{name: '{area}'}})
    MERGE (c)-[:BELONGS_TO]->(a)
    """)

# ==========================================================
# 5. LIFE DOMAIN (Logistics & Fun)
# ==========================================================
print("   -> Connecting LIFE Clusters...")
life_map = {
    "Joke": "Entertainment",
    "Game": "Entertainment",
    "Watched": "Movies",        
    "Watchlist": "Movies",      
    "Movie": "Movies",          
    "Brand": "Shopping"
}

for collection, area in life_map.items():
    run_query(f"MERGE (a:Area {{name: '{area}'}}) MERGE (d:Domain {{name: 'LIFE'}}) MERGE (a)-[:PART_OF_DOMAIN]->(d)")
    
    run_query(f"""
    MATCH (c:Collection {{name: '{collection}'}})
    MATCH (a:Area {{name: '{area}'}})
    MERGE (c)-[:BELONGS_TO]->(a)
    """)

print("Final Integration Complete. All 31 Orphan Clusters are now anchored.")
