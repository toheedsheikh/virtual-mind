# Compares the TickTick JSON with what is in Neo4j and lists items that never got 
# ingested.

import json
import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

# --- CONFIGURATION ---
INPUT_FILE = "data/private/ticktick.json"
if not os.path.exists(INPUT_FILE):
    INPUT_FILE = "data/sample/ticktick.json"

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

def list_missing():
    print(f"Loading source data from {INPUT_FILE}...")
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        source_data = json.load(f)
    
    print(f"   Found {len(source_data)} items in source file.")

    print("Fetching existing IDs from Graph...")
    # We check for nodes with the 'TickTickItem' label (or whatever label your ingestion used)
    # Based on previous scripts, it seems we used specific labels but stored the ID.
    # Let's check for ANY node with a 'ticktick_id' property OR matching ID.
    # Actually, ingest_ticktick_llm_v2.py uses `id: $id` and specific labels.
    # But it also adds `TickTick` label or similar? 
    # Let's look at ingest_ticktick_llm_v2.py logic again. 
    # It merges on `id`. So we just need to check if a node with that ID exists.
    
    query = "MATCH (n) WHERE n.id IS NOT NULL RETURN n.id as id"
    result = graph.query(query)
    existing_ids = set(record['id'] for record in result)
    
    print(f"   Found {len(existing_ids)} nodes with IDs in Graph.")

    missing_items = []
    for item in source_data:
        if item['id'] not in existing_ids:
            missing_items.append(item)

    print(f"\nANALYSIS COMPLETE")
    print(f"   Missing Items: {len(missing_items)}")
    print("---------------------------------------------------")
    
    if missing_items:
        print(f"{'ID':<25} | {'TITLE'}")
        print("-" * 60)
        for item in missing_items:
            print(f"{item['id']:<25} | {item.get('title', 'No Title')}")
    else:
        print("No missing items! Your graph is in sync.")

if __name__ == "__main__":
    list_missing()
