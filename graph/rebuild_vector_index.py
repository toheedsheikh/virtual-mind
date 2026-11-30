# Drops and recreates the Neo4j vector index.

import os
import time
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

print("Connecting to Brain...")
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

def rebuild_index():
    print("NUKING existing index...")
    try:
        graph.query("DROP INDEX virtual_mind_index IF EXISTS")
        print("   -> Index dropped.")
    except Exception as e:
        print(f"   -> Warning: {e}")

    print(" Creating NEW 768-dim Index...")
    create_query = """
    CREATE VECTOR INDEX virtual_mind_index IF NOT EXISTS
    FOR (n:Node)
    ON (n.embedding)
    OPTIONS {indexConfig: {
     `vector.dimensions`: 768,
     `vector.similarity_function`: 'cosine'
    }}
    """
    graph.query(create_query)
    print("   -> Index creation command sent.")

    print("Waiting for Index to Populate (Poling status)...")
    
    # Poll loop to check population status
    for i in range(30):
        try:
            # This query checks the specific index status
            status = graph.query("SHOW INDEXES YIELD name, state, populationPercent WHERE name = 'virtual_mind_index'")
            
            if status:
                state = status[0]['state']
                percent = status[0]['populationPercent']
                print(f"   [{i}s] Status: {state} | Populated: {percent}%")
                
                if state == "ONLINE" and percent == 100.0:
                    print("\nIndex is FULLY ONLINE and READY.")
                    return
            else:
                print(f"   [{i}s] Index not found yet...")
                
        except Exception as e:
            print(f"   Waiting... ({e})")
            
        time.sleep(2)

    print("\n Timed out waiting for 100%. Proceed with caution, or check Neo4j Browser.")

if __name__ == "__main__":
    rebuild_index()
