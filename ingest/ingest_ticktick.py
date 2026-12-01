# Loads the TickTick export into Neo4j. Gemini sorts each task into the hierarchy and 
# pulls out relationships between items.

import json
import os
import re
import time
from collections import defaultdict
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# --- 1. CONFIGURATION ---
load_dotenv()

if not os.getenv("GOOGLE_API_KEY") or not os.getenv("NEO4J_URI"):
    print("Error: Missing API credentials.")
    exit(1)

print("Connecting to Neo4j & Gemini...")
try:
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", output_dimensionality=768)
    
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        temperature=0, 
        model_kwargs={"response_mime_type": "application/json"}
    )
    print("System Online.")
except Exception as e:
    print(f"Connection Failed: {e}")
    exit(1)

# --- 2. HIERARCHY DEFINITION ---
HIERARCHY_CONTEXT = """
LEVEL 1 (DOMAINS): Personal, Career, To Do, Day, Inbox
LEVEL 2 (SECTIONS Examples): 
- Personal -> [Diet, Body, Wardrobe, Movies, All]
- Career -> [Money, College, Work, Ideas, Major Project, All]
- To Do -> [Buy, All]
"""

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

# --- 3. THE PROMPT (Updated for Tags & Relationships) ---
parser = JsonOutputParser()

CLASSIFY_PROMPT = PromptTemplate(
    template="""
    You are a Knowledge Graph Architect. Transform this TickTick task into a rich Semantic Graph Node.
    
    HIERARCHY RULES:
    {hierarchy}
    
    INPUT TASK:
    - ID: {id}
    - Title: "{title}"
    - Content: "{content}"
    - Original Project: "{project}"
    
    INSTRUCTIONS:
    1. DOMAIN LOGIC: 
       - Respect 'Original Project' if it is NOT 'Inbox'. If 'Inbox', infer the best Domain.
    
    2. TAG GENERATION (CRITICAL):
       - Do NOT just copy input tags. Analyze the Title/Content and GENERATE 3-5 high-quality semantic tags.
       - Example: If task is "Gym", tags should be ["Health", "Fitness", "Strength"].
    
    3. STRUCTURE & RELATIONSHIPS:
       - If the task implies a list/recipe/project, "Explode" content into children.
       - For each child, define the SPECIFIC RELATIONSHIP to the parent.
       - Relationship Examples: 
         - List -> Item: HAS_STEP
         - Recipe -> Ingredient: REQUIRES_INGREDIENT
         - Project -> Subtask: HAS_SUBTASK
         - Resource -> Link: CONTAINS_LINK
    
    OUTPUT JSON OBJECT:
    {{
        "domain": "String (Level 1)",
        "section": "String (Level 2)",
        "parent_node": {{
            "name": "Clean Title",
            "label": "Action/Resource/Concept/Entity",
            "properties": {{ 
                "type": "Specific Type (e.g. Routine, Goal)", 
                "generated_tags": ["tag1", "tag2", "tag3"],
                "original_project": "string"
            }}
        }},
        "children": [  
            {{
                "name": "Child Name",
                "label": "Action/Entity/Resource",
                "relationship": "SCREAMING_SNAKE_CASE_VERB", 
                "properties": {{ "type": "Subtask/Ingredient/Link" }}
            }}
        ]
    }}
    """,
    input_variables=["hierarchy", "id", "title", "content", "project"]
)

# --- 4. HELPER FUNCTIONS ---

def clean_project_name(name):
    if not name: return "Inbox"
    clean = re.sub(r'[^\w\s]', '', name).strip()
    return clean if clean else name

def get_embedding_safe(text):
    try:
        return embeddings.embed_query(text)
    except:
        return []

# Free tier keys are rate limited, so wait a few seconds between items.
# Set GEMINI_REQUEST_GAP lower if your key allows more.
REQUEST_GAP = float(os.getenv("GEMINI_REQUEST_GAP", "5"))

def ask_gemini(chain, inputs, tries=4):
    """Call the chain, waiting and retrying when Gemini is rate limited or busy."""
    for attempt in range(tries):
        try:
            return chain.invoke(inputs)
        except Exception as e:
            busy = any(code in str(e) for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if not busy or attempt == tries - 1:
                raise
            wait = 20 * (attempt + 1)
            print(f"      Gemini busy or rate limited, retrying in {wait}s...")
            time.sleep(wait)

def process_ticktick_smart(file_path):
    print(f"Reading {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Processing {len(data)} items. Generating AI Tags & Relations...")
    
    chain = CLASSIFY_PROMPT | llm | parser

    for i, item in enumerate(data):
        if not item.get('title'): continue
        
        time.sleep(REQUEST_GAP)
        
        raw_project = item.get('project', 'Inbox')
        clean_project = clean_project_name(raw_project)
        
        print(f"   [{i+1}/{len(data)}] {item['title'][:30]}...")
        
        try:
            # A. ASK GEMINI
            response = ask_gemini(chain, {
                "hierarchy": HIERARCHY_CONTEXT,
                "id": item['id'],
                "title": item.get('title', ''),
                "content": item.get('content', ''),
                "project": clean_project
            })
            
            # B. PROCESS PARENT NODE
            parent_data = response['parent_node']
            domain = response.get('domain', clean_project)
            section = response.get('section', 'All')
            
            # Embed Parent (Include generated tags in embedding for better search)
            tags_str = " ".join(parent_data['properties'].get('generated_tags', []))
            p_text = f"{parent_data['name']} ({domain}) - {tags_str}"
            p_vector = get_embedding_safe(p_text)
            
            # C. WRITE PARENT TO NEO4J
            # 1. Merge Hubs
            graph.query("""
            MERGE (d:Domain {name: $domain})
            MERGE (s:Section {name: $section})
            MERGE (s)-[:PART_OF]->(d)
            """, params={"domain": domain, "section": section})
            stats.log_node("Domain")
            stats.log_node("Section")
            stats.log_relationship(1)
            
            # 2. Merge Parent Node
            graph.query(f"""
            MERGE (p:TickTick {{id: $id}})
            SET p:`{parent_data['label']}`, p:ActionLayer, p:Node,
                p.name = $name,
                p.full_text = $text,
                p.embedding = $vector,
                p += $props,
                p.status = $status,
                p.priority = $priority
            
            // Link to Section & User
            WITH p
            MATCH (s:Section {{name: $section}})
            MATCH (u:Entity {{id: 'USER_ME'}})
            MERGE (p)-[:IN_SECTION]->(s)
            MERGE (u)-[:HAS_TASK]->(p)
            """, params={
                "id": item['id'],
                "name": parent_data['name'],
                "text": p_text,
                "vector": p_vector,
                "props": parent_data.get('properties', {}),  # AI tags
                # status and priority come from TickTick itself, the chat app
                # uses them for "what should I do" questions
                "status": item.get('status', 'Active'),
                "priority": item.get('priority', 0),
                "section": section
            })
            stats.log_node(parent_data['label'])
            stats.log_relationship(2) # IN_SECTION, HAS_TASK
            
            # D. PROCESS CHILDREN (Explosion with Dynamic Relations)
            children = response.get('children', [])
            if children:
                print(f"      ↳ Linking {len(children)} children...")
                for idx, child in enumerate(children):
                    child_id = f"{item['id']}_{idx}"
                    c_text = child['name']
                    c_vector = get_embedding_safe(c_text)
                    
                    # Get Dynamic Relationship (Default to CONTAINS if missing)
                    rel_type = child.get('relationship', 'CONTAINS').upper().replace(" ", "_")
                    
                    graph.query(f"""
                    MERGE (c:TickTickChild {{id: $cid}})
                    SET c:`{child['label']}`, c:Node,
                        c.name = $name,
                        c.embedding = $vector,
                        c += $props
                    
                    // Link Child to Parent with DYNAMIC relationship
                    WITH c
                    MATCH (p:TickTick {{id: $pid}})
                    MERGE (p)-[:`{rel_type}`]->(c)
                    """, params={
                        "cid": child_id,
                        "pid": item['id'],
                        "name": c_text,
                        "vector": c_vector,
                        "props": child.get('properties', {})
                    })
                    stats.log_node(child['label'])
                    stats.log_relationship(1)

        except Exception as e:
            print(f"      Error processing item: {e}")
            stats.log_fail()
            continue

    # E. POST-PROCESSING: MAP SECTIONS TO CONTEXTS
    print("Bridging Actions to Contexts...")
    res = graph.query("""
    MATCH (s:Section), (c:Context)
    WHERE s.name = c.name
    MERGE (s)-[:MAPS_TO]->(c)
    RETURN count(*) as count
    """)
    count = res[0]['count'] if res else 0
    stats.log_relationship(count)

    stats.print_summary()
    print("TickTick Ingestion Complete.")

if __name__ == "__main__":
    path = "data/private/ticktick.json"
    if not os.path.exists(path):
        path = "data/sample/ticktick.json"
    process_ticktick_smart(path)