import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Robust env loading
env_path = find_dotenv()
load_dotenv(env_path, override=True)

STATS_FILE = "complete_rewiring_stats.md"

class RealTimeStats:
    def __init__(self):
        self.start_time = datetime.now()
        # Initialize lists for summary
        self.created_links = []
        self.labeled_nodes = []
        self.errors = [] 
        
        # Initialize file with header
        with open(STATS_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n\n# Phase 2 Run (Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n")

    def log_event(self, category, message):
        """Append a single event to the file immediately."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        with open(STATS_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] **{category}:** {message}\n")
            
        # Track for summary
        if category == "CREATE":
            self.created_links.append(message)
        elif category == "LABEL":
            self.labeled_nodes.append(message)
        elif category == "ERROR":
            self.errors.append(message)

    def log_header(self, title):
        with open(STATS_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n## {title}\n\n")

    def log_error(self, message):
        self.log_event("ERROR", message)

    def save_summary(self):
        with open(STATS_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n## Phase 2: Architect (New Links)\n")
            f.write(f"- Created: {len(self.created_links)}\n")
            f.write(f"- Re-Labeled Nodes: {len(self.labeled_nodes)}\n")
            f.write(f"- Errors: {len(self.errors)}\n\n")

stats = RealTimeStats()

print("🔌 Connecting to Brain for Complete Rewiring...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # Model Selection Logic with Fallback
    requested_model = "gemini-2.5-flash-lite"
    fallback_model = "gemini-1.5-flash"
    
    try:
        print(f"   Attempting to use requested model: {requested_model}")
        llm = ChatGoogleGenerativeAI(model=requested_model, temperature=0)
        # Simple test to verify model exists/works
        llm.invoke("test")
        stats.log_event("SYSTEM", f"Using model: {requested_model}")
        print("   ✅ Model verified.")
    except Exception as e:
        print(f"   ⚠️ Requested model '{requested_model}' failed/not found. Falling back to '{fallback_model}'.")
        print(f"      Error: {e}")
        llm = ChatGoogleGenerativeAI(model=fallback_model, temperature=0)
        stats.log_event("SYSTEM", f"Fallback to model: {fallback_model}")

    print("✅ Connected to Graph and LLM.")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
    stats.log_error(f"Connection Failed: {e}")
    exit(1)

parser = JsonOutputParser()

# =========================================================
# STANDARD DEFINITION
# =========================================================
STANDARD_TEXT = """
RELATIONSHIP STANDARDS:
- HAS_TASK (Me -> Action)
- ADVANCES_GOAL (Action -> Concept)
- IMPACTS (Action -> Event)
- REQUIRES (Action/Resource -> Resource/Entity)
- ACQUIRES (Action -> Entity)
- REALIZES_IDEA (Project -> Concept)
- TEACHES (Resource -> Concept)
- KNOWS (Entity -> Entity)
- INSPIRES (Resource -> Concept)
- AUTHORED (Entity -> Resource)
- NEXT_STEP (Action -> Action)
- ASSOCIATED_WITH (Concept <-> Entity)
- RELATED_TO (Fallback)

LABEL STANDARDS:
- Action: Things you DO (Task, Routine, Project).
- Concept: Things you THINK (Idea, Goal, Vision).
- Resource: Things you CONSUME (Book, Video, Link).
- Entity: Real OBJECTS/PEOPLE (Person, Brand, Ingredient).
- Event: Data POINTS (Metric, Log).
- Collection: LISTS/GROUPS.
"""

# =========================================================
# PHASE 1: THE AUDITOR
# =========================================================
AUDIT_PROMPT = PromptTemplate(
    template="""
    You are the Knowledge Graph Auditor. Review this EXISTING relationship.
    
    RELATIONSHIP: ({source_name}) --[{rel_type}]--> ({target_name})
    SOURCE NODE: {source_text}
    TARGET NODE: {target_text}

    """ + STANDARD_TEXT + """

    TASK:
    1. Does this relationship make logical sense?
    2. Is it the BEST standard type? (e.g. Change 'CONTAINS' to 'REQUIRES' if it's a dependency).
    3. If invalid or weak, DELETE it.

    OUTPUT JSON:
    {{
        "action": "KEEP" or "DELETE" or "REPLACE",
        "new_type": "REQUIRED_IF_REPLACE",
        "reason": "Explanation"
    }}
    """,
    input_variables=["source_name", "target_name", "rel_type", "source_text", "target_text"]
)

def run_audit():
    print("🕵️  Phase 1: Auditing Existing Semantic Links...")
    stats.log_header("Phase 1: Audit")
    
    query = """
    MATCH (a)-[r]->(b)
    WHERE NOT type(r) IN ['HAS_DOMAIN', 'PART_OF_DOMAIN', 'BELONGS_TO', 'CONTAINS', 'HAS_SUBTASK', 'HAS_STEP']
      AND NOT a:Domain AND NOT b:Domain
    RETURN elementId(r) as rid, type(r) as rtype, 
           elementId(a) as aid, a.name as aname, a.semantic_text as atext,
           elementId(b) as bid, b.name as bname, b.semantic_text as btext
    """
    try:
        links = graph.query(query)
    except Exception as e:
        stats.log_error(f"Failed to fetch links for audit: {e}")
        return

    print(f"   Found {len(links)} links to audit.")
    stats.log_event("AUDIT", f"Scanning {len(links)} existing links.")

    for i, link in enumerate(links):
        if (i+1) % 10 == 0: print(f"   Audited {i+1}/{len(links)}...")
        
        # Rate Limit check
        time.sleep(1.0) 
        
        try:
            chain = AUDIT_PROMPT | llm
            raw_res = chain.invoke({
                "source_name": link['aname'],
                "target_name": link['bname'],
                "rel_type": link['rtype'],
                "source_text": (link.get('atext') or '')[:300],
                "target_text": (link.get('btext') or '')[:300]
            })
            
            try:
                decision = parser.parse(raw_res.content)
            except:
                continue

            action = decision.get('action', 'KEEP').upper()
            
            if action == "DELETE":
                graph.query(f"MATCH ()-[r]->() WHERE elementId(r) = $rid DELETE r", params={'rid': link['rid']})
                msg = f"{link['aname']} --[{link['rtype']}]--> {link['bname']}"
                print(f"      🗑️ DELETE: {msg}")
                stats.log_event("DELETE", msg)
                
            elif action == "REPLACE":
                new_type = decision.get('new_type', 'RELATED_TO').upper().replace(" ", "_")
                if new_type != link['rtype']:
                    graph.query(f"""
                    MATCH (a)-[old]->(b) WHERE elementId(old) = $rid
                    CREATE (a)-[new:`{new_type}`]->(b)
                    SET new = properties(old), new.audit_reason = $reason
                    DELETE old
                    """, params={'rid': link['rid'], 'reason': decision.get('reason', '')})
                    msg = f"{link['aname']} --[{link['rtype']}]--> {link['bname']}  >>>  [{new_type}]"
                    print(f"      🔄 REPLACE: {msg}")
                    stats.log_event("REPLACE", msg)
            else:
                # Optional: Log kept links if verbose, but skipping to save space for now
                pass

        except Exception as e:
            stats.log_error(f"Audit Error on {link['aname']}->{link['bname']}: {e}")

    stats.log_event("SYSTEM", "Phase 1 Audit Complete.")

# =========================================================
# PHASE 2: THE ARCHITECT
# =========================================================
BUILD_PROMPT = PromptTemplate(
    template="""
    You are the Synapse Architect. Connect these two nodes if logical.

    NODE A: {source_text}
    LABELS A: {source_labels}
    
    NODE B: {target_text}
    LABELS B: {target_labels}

    """ + STANDARD_TEXT + """

    OUTPUT JSON:
    {{
        "should_connect": true/false,
        "relationship": "TYPE",
        "properties": {{ "nuance": "..." }},
        "node_a_new_label": "Label" or null,
        "node_b_new_label": "Label" or null
    }}
    """,
    input_variables=["source_text", "source_labels", "target_text", "target_labels"]
)

def run_architect():
    print("\n🧠 Phase 2: Scanning for NEW synapses...")
    stats.log_header("Phase 2: Architect (New Connections)")
    
    # 1. Fetch Candidates
    query_nodes = """
    MATCH (n:Node) 
    WHERE n.embedding IS NOT NULL 
      AND n.semantic_text IS NOT NULL
      AND NOT n:Domain AND NOT n:Area AND NOT n:Me
    RETURN elementId(n) as id, n.name as name, n.semantic_text as text, n.embedding as vector, labels(n) as labels
    """
    try:
        nodes = graph.query(query_nodes)
        print(f"   Targeting {len(nodes)} source nodes...")
        stats.log_event("ARCHITECT", f"Scanning {len(nodes)} nodes for new connections.")
    except Exception as e:
        stats.log_error(f"Failed to fetch nodes for architect: {e}")
        return

    for i, source in enumerate(nodes):
        if (i+1) % 10 == 0: print(f"   Processed {i+1} nodes...")
        
        candidates_query = """
        MATCH (source) WHERE elementId(source) = $source_id
        CALL db.index.vector.queryNodes('virtual_mind_index', 6, $vector)
        YIELD node as target, score
        WHERE score > 0.82 
          AND elementId(target) <> $source_id
          AND NOT (target)--(source)
          AND NOT target:Domain AND NOT target:Area AND NOT target:Me
        RETURN elementId(target) as id, target.name as name, target.semantic_text as text, labels(target) as labels
        """
        
        try:
            candidates = graph.query(candidates_query, params={"vector": source['vector'], "source_id": source['id']})
        except Exception as e:
            stats.log_error(f"Vector search failed for {source['name']}: {e}")
            continue

        for target in candidates:
            time.sleep(2.0) # Optimized from 4.0s
            
            try:
                chain = BUILD_PROMPT | llm 
                raw_res = chain.invoke({
                    "source_text": (source.get('text') or '')[:500],
                    "source_labels": source['labels'],
                    "target_text": (target.get('text') or '')[:500],
                    "target_labels": target['labels']
                })

                try:
                    decision = parser.parse(raw_res.content)
                except:
                    continue
                
                # Apply Labels
                if decision.get('node_a_new_label'):
                    lbl = decision['node_a_new_label']
                    if lbl in ["Action", "Concept", "Resource", "Entity", "Event", "Collection"]:
                        graph.query(f"MATCH (n) WHERE elementId(n) = $id SET n:{lbl}", params={'id': source['id']})
                        stats.log_event("LABEL", f"{source['name']} -> +{lbl}")

                if decision.get('node_b_new_label'):
                    lbl = decision['node_b_new_label']
                    if lbl in ["Action", "Concept", "Resource", "Entity", "Event", "Collection"]:
                        graph.query(f"MATCH (n) WHERE elementId(n) = $id SET n:{lbl}", params={'id': target['id']})
                        stats.log_event("LABEL", f"{target['name']} -> +{lbl}")
                
                # Create Link
                if decision.get('should_connect'):
                    rel_type = decision.get('relationship', 'RELATED_TO').upper().replace(" ", "_")
                    props = decision.get('properties', {})
                    
                    graph.query(f"""
                    MATCH (a), (b)
                    WHERE elementId(a) = $aid AND elementId(b) = $bid
                    MERGE (a)-[r:`{rel_type}`]->(b)
                    SET r += $props, r.ai_generated = true
                    """, params={"aid": source['id'], "bid": target['id'], "props": props})
                    
                    msg = f"{source['name']} --[{rel_type}]--> {target['name']}"
                    print(f"      ✨ CREATE: {msg}")
                    stats.log_event("CREATE", msg)
                    
            except Exception as e:
                stats.log_error(f"Architect Error: {e}")
                continue

if __name__ == "__main__":
    try:
        # run_audit()      # Phase 1
        run_architect()  # Phase 2
    except KeyboardInterrupt:
        print("\n🛑 Interrupted.")
        stats.log_event("SYSTEM", "Script interrupted by user.")
    except Exception as e:
        print(f"\n❌ Fatal Error: {e}")
        stats.log_error(f"Fatal Error: {e}")
    finally:
        stats.save_summary()
        print(f"🎉 Complete. Stats saved to {STATS_FILE}")
