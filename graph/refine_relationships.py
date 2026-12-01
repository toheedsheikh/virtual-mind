# Replaces generic CONTAINS edges with more specific ones (HAS_STEP, REQUIRES_INGREDIENT, 
# ...) using Gemini. Writes relationship_refinement_stats.md.

import os
import json
import time
from collections import defaultdict
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# --- CONFIGURATION ---
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD")
)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    temperature=0, # Deterministic logic
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

parser = JsonOutputParser()

# --- STATS TRACKER ---
class RefinementStats:
    def __init__(self):
        self.refined_count = 0
        self.errors = 0
        self.rel_types = defaultdict(int)

    def log_success(self, rel_type):
        self.refined_count += 1
        self.rel_types[rel_type] += 1

    def log_error(self):
        self.errors += 1

    def save_report(self, filename="relationship_refinement_stats.md"):
        with open(filename, "w", encoding="utf-8") as f:
            f.write("# Relationship Refinement Stats\n\n")
            f.write(f"**Total Refined:** {self.refined_count}\n")
            f.write(f"**Errors:** {self.errors}\n\n")
            f.write("## Relationship Types Created\n")
            for rel, count in sorted(self.rel_types.items(), key=lambda x: x[1], reverse=True):
                f.write(f"- **{rel}**: {count}\n")
        print(f"Stats saved to {filename}")

stats = RefinementStats()

# --- THE PROMPT ---
RELATIONSHIP_PROMPT = PromptTemplate(
    template="""
    You are a Knowledge Graph Architect. Upgrade the generic relationship between these two nodes into a specific, semantic one.
    
    PARENT NODE:
    - Name: "{parent_name}"
    - Label: {parent_label}
    
    CHILD NODE:
    - Name: "{child_name}"
    - Label: {child_label}
    - Text Context: "{child_text}"
    
    Current Relationship: CONTAINS / BELONGS_TO (Generic)
    
    INSTRUCTIONS:
    1. Analyze the context.
    2. Determine the most accurate relationship type (e.g., REQUIRES_INGREDIENT, HAS_STEP, BLOCKS, CONTRIBUTES_TO, AUTHORED_BY, DEFINES).
    3. Return the relationship type in SCREAMING_SNAKE_CASE.
    
    OUTPUT JSON ONLY:
    {{
        "relationship": "REQUIRES_INGREDIENT",
        "reason": "Milk is an ingredient for a shake."
    }}
    """,
    input_variables=["parent_name", "parent_label", "child_name", "child_label", "child_text"]
)

def run_llm_refinement():
    print("Starting LLM Relationship Refinement...")
    
    # 1. FIND GENERIC LINKS
    # We look for 'CONTAINS' links starting from Collections (the parents of your items)
    query_fetch = """
    MATCH (p:Collection)-[r:CONTAINS]->(c:Node)
    WHERE r.refined IS NULL OR r.refined = false
    RETURN elementId(p) as pid, p.name as pname, labels(p) as plabels,
           elementId(c) as cid, c.name as cname, labels(c) as clabels, c.full_text as ctext
    LIMIT 20
    """
    
    while True:
        batch = graph.query(query_fetch)
        if not batch:
            print("No more generic relationships found to refine.")
            break
            
        print(f"   Processing batch of {len(batch)} links...")
        
        for row in batch:
            try:
                # Rate Limit Handling (15 RPM = 1 req / 4s)
                time.sleep(4)

                # 2. ASK GEMINI
                chain = RELATIONSHIP_PROMPT | llm | parser
                result = chain.invoke({
                    "parent_name": row['pname'],
                    "parent_label": row['plabels'][0], # Just take the first label
                    "child_name": row['cname'],
                    "child_label": row['clabels'][0],
                    "child_text": row['ctext'][:100] if row['ctext'] else ""
                })
                
                new_rel = result['relationship'].upper().replace(" ", "_")
                
                print(f"      {row['pname']} --[{new_rel}]--> {row['cname']}")
                
                # 3. UPDATE GRAPH
                # Create specific edge, mark generic edge as refined (or delete it)
                update_query = f"""
                MATCH (p), (c)
                WHERE elementId(p) = $pid AND elementId(c) = $cid
                MATCH (p)-[old:CONTAINS]->(c)
                MERGE (p)-[new:`{new_rel}`]->(c)
                SET old.refined = true  // We mark it instead of deleting so we don't process it again
                """
                
                graph.query(update_query, params={
                    "pid": row['pid'],
                    "cid": row['cid']
                })
                
                stats.log_success(new_rel)
                
            except Exception as e:
                print(f"      Error: {e}")
                stats.log_error()
                # Mark as processed so we don't loop forever
                graph.query("MATCH (p)-[r:CONTAINS]->(c) WHERE elementId(p)=$pid AND elementId(c)=$cid SET r.refined=true", 
                            params={"pid": row['pid'], "cid": row['cid']})
        
        # Save stats after each batch
        stats.save_report()

if __name__ == "__main__":
    run_llm_refinement()
