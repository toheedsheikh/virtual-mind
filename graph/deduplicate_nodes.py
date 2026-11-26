# Finds nodes with the same name and merges them. Needs the APOC plugin in Neo4j.

import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

print("Connecting to Neo4j for De-Duplication...")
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

def run_merge_protocol():
    print("Starting Entity Resolution Protocol...")
    
    # We use APOC's advanced merging capabilities
    # fails without APOC
    
    query = """
    MATCH (n:Node)
    WHERE n.name IS NOT NULL AND size(n.name) > 2 // Ignore tiny noise
    
    WITH toLower(n.name) as key, collect(n) as nodes, count(*) as count
    WHERE count > 1
    
    // Pick the best node to keep (The "Master")
    // Preference: Nodes that are already typed (e.g. Ingredient, Brand) over generic ones
    CALL {
        WITH nodes
        WITH nodes, 
             [x IN nodes WHERE 'Ingredient' IN labels(x) OR 'Brand' IN labels(x) OR 'Domain' IN labels(x)] + nodes AS candidates
        WITH head(candidates) as master, [x IN nodes WHERE x <> head(candidates)] as duplicates
        
        UNWIND duplicates as dup
        CALL apoc.refactor.mergeNodes([master, dup], {
            properties: {
                embedding: 'overwrite', // Keep Master's vector
                id: 'overwrite',        // Keep Master's ID
                name: 'overwrite',
                description: 'combine',
                labels: 'combine'       // Merge labels (e.g. becomes :Ingredient:TickTickChild)
            },
            mergeRels: true
        })
        YIELD node
        RETURN count(node) as merged
    }
    RETURN sum(merged) as Total_Merges
    """
    
    try:
        result = graph.query(query)
        # result is usually a list of dicts, e.g. [{'Total_Merges': 5}]
        # Handle case where result might be empty or None
        if result and len(result) > 0:
             print(f"Merged {result[0]['Total_Merges']} duplicates.")
        else:
             print("No duplicates found or merge query returned no results.")

    except Exception as e:
        print(f"Error (Do you have APOC installed?): {e}")
        print("   If you lack APOC, I can provide a pure Cypher fallback.")

if __name__ == "__main__":
    run_merge_protocol()
