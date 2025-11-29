import json
import os
import time
from typing import List
from dotenv import load_dotenv
import sys

# --- LIBRARIES ---
# pip install langchain langchain-community langchain-experimental langchain-google-genai neo4j
from langchain_community.graphs import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document
from langchain_community.vectorstores import Neo4jVector

# --- 1. CONFIGURATION ---
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not all([GOOGLE_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    print("❌ Missing API Keys in .env file.")
    print("Please ensure GOOGLE_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD are set.")
    sys.exit(1)

os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# --- 2. INITIALIZE BRAIN ---
print("🔌 Connecting to your Virtual Mind (Neo4j)...")
# We use temperature=0 to force the AI to be a strict logic engine, not creative.
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0) 
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

try:
    graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD)
except Exception as e:
    print(f"❌ Failed to connect to Neo4j: {e}")
    sys.exit(1)

# --- 3. THE PERFECTIONIST ONTOLOGY (19 NODES) ---
# This is the "Constitution" of your mind. The AI is forbidden from creating
# any node that is not in this list.
allowed_nodes = [
    # ACTION & PROGRESS
    "Goal", "Project", "Milestone", "Task", "Routine", "Drill",
    
    # KNOWLEDGE & SKILLS
    "Topic", "Skill", "Certification", "Resource", "Principle", "Idea",
    "Decision", "Option", "Criteria", # Decision Matrix
    
    # CONTEXT & TRUST
    "Context", "Day", "Source",
    
    # ENTITIES
    "Person", "Role", "Organization", "Location", "Event",
    
    # QUANTIFIED SELF
    "Metric", "Asset",
    
    # SAFETY NET
    "Snippet" 
]

allowed_relationships = [
    # Action Logic
    "CONTRIBUTES_TO", # Task -> Project
    "MILESTONE_OF",   # Milestone -> Project
    "EVOLVES_INTO",   # Idea -> Project
    "INCLUDES",       # Routine -> Drill/Task
    
    # Contextual Logic (Mood & Time)
    "APPLIES_TO",     # Principle -> Context
    "HAS_CONTEXT",    # Snippet/Task -> Context ("Clean Room" -> "Low Energy")
    "HAPPENED_ON",    # Snippet/Event -> Day
    
    # Knowledge Logic
    "GOVERNS",        # Principle -> Topic
    "TEACHES",        # Resource -> Topic
    "BASED_ON",       # Project -> Idea
    "REQUIRES",       # Project -> Resource/Asset
    "DEPENDS_ON",     # Skill -> Skill
    
    # Decision Logic
    "CONSIDERS", "SATISFIES", "RISKS",

    # Social & Physical
    "KNOWS",          # Person -> Person
    "LOCATED_AT",     # Person/Event -> Location
    "WORKS_FOR",      # Person -> Organization
    "HOLDS_ROLE",     # Person -> Role
    "ATTENDED",       # Person -> Event
    "HOSTS",          # Organization -> Event
    "OWNS",           # Person -> Asset
    
    # Tracking
    "TRACKS",         # Metric -> Goal
    "MENTIONS",       # Snippet -> Person
    "CITED_FROM",     # Snippet -> Source
    "RELATED_TO"      # Fallback glue
]

# The Engine that enforces the schema
llm_transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=allowed_nodes,
    allowed_relationships=allowed_relationships,
    strict_mode=True # STRICT MODE: Rejects anything not in the lists above
)

# --- 4. DATA PROCESSING FUNCTIONS ---

def process_ticktick(file_path):
    """
    Reads TickTick JSON.
    FUNCTION: Performs 'Context Injection' to bake metadata (Priority, Status)
    into the text so the LLM doesn't miss it.
    """
    print(f"⏳ Reading TickTick: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("⚠️ TickTick file not found. Skipping.")
        return []

    items = data if isinstance(data, list) else data.get('ticktick_all_data', [])
    
    docs = []
    for item in items:
        # 1. GATEKEEPER LOGIC
        # Significant if: Priority >= 3 OR Content > 50 chars OR Specific Projects
        priority = item.get('priority', 0)
        content = item.get('content', '') or ""
        project = item.get('project', 'Inbox')
        
        is_significant = (priority >= 3) or (len(content) > 50) or (project in ["Career", "Personal", "Goals"])
        
        # 2. CONTEXT INJECTION (The Perfectionist Trick)
        # We explicitly write properties into the string.
        text_payload = (
            f"Task: {item.get('title')}\n"
            f"Details: {content}\n"
            f"Context: Project is '{project}'. Priority is {priority}. Status is {'Done' if item.get('status')!=0 else 'Active'}."
        )
        
        # 3. METADATA
        meta = {
            "source": "TickTick", 
            "id": str(item.get('id')), 
            "created": str(item.get('created_time')),
            "type": "Graph" if is_significant else "Inbox" # The Sorting Hat
        }
        docs.append(Document(page_content=text_payload, metadata=meta))
    
    return docs

def process_apple_notes(file_path):
    """
    Reads Notes Text Dump.
    FUNCTION: Splits massive text blobs into 'Semantic Chunks' using a custom separator.
    """
    print(f"⏳ Reading Notes: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print("⚠️ Notes file not found. Skipping.")
        return []

    # Using ';' as separator based on your specific note structure
    chunks = text.split(";") 
    
    docs = []
    for i, chunk in enumerate(chunks):
        clean_chunk = chunk.strip()
        if len(clean_chunk) < 3: continue 
        
        # Almost all notes are treated as "Graph" worthy to extract Ideas/Principles
        docs.append(Document(
            page_content=clean_chunk,
            metadata={"source": "AppleNotes", "id": f"note_{i}", "type": "Graph"}
        ))
    
    return docs

# --- 5. MAIN INGESTION PIPELINE ---

def ingest_universal_mind():
    # --- STEP 1: GATHER NEW DATA ---
    ticktick_docs = process_ticktick("ticktick_all_data.json")
    note_docs = process_apple_notes("notes_dump.txt")
    all_docs = ticktick_docs + note_docs
    
    if not all_docs:
        print("❌ No data found.")
        return

    # --- STEP 2: CHECKPOINTING (The Safety Net) ---
    print("🕵️  Checking database for existing memories to avoid duplicates...")
    try:
        # We ask Neo4j for the list of IDs it already has.
        # Note: We assume every Document node has an 'id' property from our metadata.
        existing_ids_result = graph.query("MATCH (d:Document) RETURN d.id as id")
        existing_ids = set([row['id'] for row in existing_ids_result])
        print(f"✅ Found {len(existing_ids)} existing items in the Mind.")
    except Exception as e:
        print(f"⚠️ Could not check existing IDs (First run?): {e}")
        existing_ids = set()

    # Filter out docs that are already in the DB
    new_docs = [d for d in all_docs if d.metadata['id'] not in existing_ids]
    
    if not new_docs:
        print("🎉 No new data to process! Your Mind is up to date.")
        return

    print(f"� Starting ingestion for {len(new_docs)} NEW items...")

    # --- STEP 3: SORT LANES ---
    lane_a_docs = [d for d in new_docs if d.metadata["type"] == "Graph"]
    lane_b_docs = [d for d in new_docs if d.metadata["type"] == "Inbox"]

    # --- STEP 4: BATCH PROCESSING LANE A (Prevents API Timeouts) ---
    BATCH_SIZE = 10  # Process 10 items at a time
    
    if lane_a_docs:
        print(f"🧠 Processing {len(lane_a_docs)} 'Mind Palace' items in batches of {BATCH_SIZE}...")
        
        for i in range(0, len(lane_a_docs), BATCH_SIZE):
            batch = lane_a_docs[i : i + BATCH_SIZE]
            print(f"   ...Batch {i//BATCH_SIZE + 1}: Items {i} to {i+len(batch)}")
            
            try:
                # 1. AI Extraction
                graph_documents = llm_transformer.convert_to_graph_documents(batch)
                
                # 2. Save to DB Immediately
                graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)
                print(f"   ✅ Batch saved.")
                
            except Exception as e:
                print(f"   ❌ ERROR in Batch {i//BATCH_SIZE + 1}: {e}")
                print("   ⚠️ Continuing to next batch...")
                # We continue so one bad note doesn't stop the whole process

    # --- STEP 5: BATCH PROCESSING LANE B (Inbox) ---
    if lane_b_docs:
        print(f"📥 Dumping {len(lane_b_docs)} 'Inbox' items...")
        
        # Neo4jVector usually handles batching internally, but let's be safe
        try:
            inbox_store = Neo4jVector.from_existing_graph(
                embedding=embeddings,
                url=NEO4J_URI,
                username=NEO4J_USERNAME,
                password=NEO4J_PASSWORD,
                index_name="inbox_index",
                node_label="Inbox", 
                text_node_properties=["text", "source", "title"], 
                embedding_node_property="embedding"
            )
            
            # Helper to flatten text
            for d in lane_b_docs:
                d.page_content = d.page_content
            
            # Add documents (LangChain handles batching for vectors efficiently)
            inbox_store.add_documents(lane_b_docs)
            print("✅ Inbox items saved.")
            
        except Exception as e:
            print(f"❌ Error in Lane B: {e}")

    print("🎉 Virtual Mind Sync Complete.")

if __name__ == "__main__":
    ingest_universal_mind()
