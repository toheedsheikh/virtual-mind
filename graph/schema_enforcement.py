# Rebuilds the semantic_text of every node from a per-prefix template (name, status,
# context, full text). No embeddings are created here, that happens afterwards.

import os
import json
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

print("Connecting to Brain for Schema Standardization (No Embeddings)...")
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

# ==============================================================================
# 1. THE MASTER TEMPLATE (PREFIX_CONFIG)
# ==============================================================================
PREFIX_CONFIG = {
    # ACTION LAYER (Priority 100)
    "gl_":  {"priority_score": 100, "template": "Goal: {name}. Domain: {domain}. Status: {status}. {full_text}"},
    "rt_":  {"priority_score": 95,  "template": "Routine: {name}. Frequency: {frequency}. Time: {time_of_day}. {full_text}"},
    "wo_":  {"priority_score": 90,  "template": "Exercise: {name}. Type: {type}. Context: {context}. {full_text}"},
    "beh_": {"priority_score": 90,  "template": "Habit: {name}. Status: {status}. Type: {type}. {full_text}"},
    "m_act_":{"priority_score": 85, "template": "Task: {name}. Status: {status}. Priority: {priority}. {full_text}"},
    "sp_":  {"priority_score": 80,  "template": "Skill Drill: {name}. Context: {context}. {full_text}"},
    "lk_":  {"priority_score": 80,  "template": "Research Item: {name}. Status: {status}. {full_text}"},

    # CONCEPT LAYER (Priority 80)
    "vis_": {"priority_score": 80, "template": "Vision: {name}. Sentiment: {sentiment}. Type: {type}. {full_text}"},
    "idea_":{"priority_score": 75, "template": "Idea: {name}. Status: {status}. Potential: {potential}. {full_text}"},
    "knw_": {"priority_score": 70, "template": "Knowledge Fact: {name}. Type: {type}. {full_text}"},
    "para_":{"priority_score": 70, "template": "Mental Framework: {name}. Context: {context}. {full_text}"},
    "obs_": {"priority_score": 65, "template": "Insight: {name}. Sentiment: {sentiment}. {full_text}"},
    "refl_":{"priority_score": 65, "template": "Self-Reflection: {name}. Context: {context}. {full_text}"},
    "si_":  {"priority_score": 60, "template": "Improvement Area: {name}. Status: {status}. {full_text}"},
    "alt_": {"priority_score": 60, "template": "Strategy: {name}. Context: {context}. {full_text}"},
    "soc_res_":{"priority_score": 55, "template": "Social Principle: {name}. Context: {context}. {full_text}"},
    "qt_":  {"priority_score": 50, "template": "Quote: {name}. Source: {source}. {full_text}"},
    "mot_": {"priority_score": 50, "template": "Motivation: {name}. Sentiment: {sentiment}. {full_text}"},

    # RESOURCE LAYER (Priority 60)
    "bk_":  {"priority_score": 60, "template": "Book: {name}. Status: {status}. {full_text}"},
    "tw_":  {"priority_score": 55, "template": "Watchlist Item: {name}. Status: {status}. {full_text}"},
    "wd_":  {"priority_score": 55, "template": "Watched Movie: {name}. Status: {status}. {full_text}"},
    "rcp_": {"priority_score": 50, "template": "Recipe: {name}. Cuisine: {cuisine}. {full_text}"},
    "fl_":  {"priority_score": 45, "template": "Script/Line: {name}. Context: {context}. {full_text}"},
    "jk_":  {"priority_score": 40, "template": "Joke: {name}. Tone: {tone}. {full_text}"},
    "lnk_": {"priority_score": 30, "template": "Link: {name}. URL: {url}. {full_text}"},

    # ENTITY & EVENT (Priority 40/20)
    "ppl_": {"priority_score": 40, "template": "Person: {name}. Context: {context}. {full_text}"},
    "inf_": {"priority_score": 40, "template": "Influencer: {name}. Role: {role}. {full_text}"},
    "shop_": {"priority_score": 35, "template": "Brand/Store: {name}. Context: {context}. {full_text}"},
    "food_": {"priority_score": 30, "template": "Ingredient: {name}. Context: {context}. {full_text}"},
    "wt_":  {"priority_score": 20, "template": "Weight Log: {name}. Date: {date}. Value: {value} {unit}. {full_text}"}
}

DEFAULT_TEMPLATE = "Node: {name}. Type: {type}. Context: {context}. {full_text}"

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def resolve_config(node_id):
    best_conf = None
    best_score = -1
    for prefix, conf in PREFIX_CONFIG.items():
        if node_id.startswith(prefix):
            if conf['priority_score'] > best_score:
                best_score = conf['priority_score']
                best_conf = conf
    return best_conf

def clean_properties(props):
    new_props = props.copy()
    
    # 1. Fix Text
    if 'text' in new_props and 'full_text' not in new_props:
        new_props['full_text'] = new_props['text']
    if 'text' in new_props:
        del new_props['text'] 
    if 'content' in new_props and 'full_text' not in new_props:
         new_props['full_text'] = new_props['content']
    if 'content' in new_props:
         del new_props['content']
        
    # 2. Fix Priority
    if 'priority' in new_props:
        try:
            new_props['priority'] = int(new_props['priority'])
        except:
            new_props['priority'] = 0
            
    # 3. Defaults for Safety
    required_keys = ['name', 'full_text', 'status', 'priority', 'context', 
                     'domain', 'type', 'frequency', 'time_of_day', 
                     'cuisine', 'tone', 'url', 'role', 'date', 'value', 
                     'unit', 'sentiment', 'potential', 'source']
    
    for key in required_keys:
        if key not in new_props or new_props[key] is None:
            new_props[key] = "" 
            
    return new_props

# ==============================================================================
# 3. MAIN EXECUTION LOOP
# ==============================================================================
def update_all_nodes():
    print("Fetching all nodes for Schema Enforcement...")
    
    query_fetch = "MATCH (n:Node) RETURN elementId(n) as id, n.id as nid, properties(n) as props"
    nodes = graph.query(query_fetch)
    
    print(f"   Processing {len(nodes)} nodes...")
    
    stats = {"total": 0, "by_prefix": {}}

    for i, record in enumerate(nodes):
        element_id = record['id']
        node_id = record['nid'] if record['nid'] else "unknown"
        raw_props = record['props']
        
        # Stats collection
        prefix = "unknown"
        for p in PREFIX_CONFIG.keys():
            if node_id.startswith(p):
                prefix = p
                break
        stats["by_prefix"][prefix] = stats["by_prefix"].get(prefix, 0) + 1
        stats["total"] += 1

        # A. Standardize Properties
        clean_props = clean_properties(raw_props)
        
        # B. Select Template
        config = resolve_config(node_id)
        template = config['template'] if config else DEFAULT_TEMPLATE
        
        # C. Build Semantic String (Saved as text, not vector yet)
        try:
            semantic_text = template.format(**clean_props)
        except KeyError:
            semantic_text = f"{clean_props.get('name', 'Node')}: {clean_props.get('full_text', '')}"
            
        if (i+1) % 100 == 0: print(f"   Updated {i+1}...")
        
        # E. Write Back to DB (NO EMBEDDINGS)
        graph.query("""
        MATCH (n) WHERE elementId(n) = $eid
        SET n += $new_props,
            n.semantic_text = $sem_text
        REMOVE n.text, n.content
        """, params={
            "eid": element_id,
            "new_props": clean_props,
            "sem_text": semantic_text
        })

    # Write stats to MD file
    with open("schema_stats.md", "w") as f:
        f.write("# Schema Enforcement Stats\n\n")
        f.write(f"**Total Nodes Processed:** {stats['total']}\n\n")
        f.write("## Breakdown by Prefix\n")
        f.write("| Prefix | Count |\n|---|---|\n")
        # Sort by count desc
        sorted_stats = sorted(stats["by_prefix"].items(), key=lambda x: x[1], reverse=True)
        for k, v in sorted_stats:
            f.write(f"| `{k}` | {v} |\n")
    print("   Stats written to schema_stats.md")

if __name__ == "__main__":
    update_all_nodes()
    print("Schema Enforced. 'full_text' and 'semantic_text' populated. Ready for Embedding.")
