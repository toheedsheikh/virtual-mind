import streamlit as st
import os
import json
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# --- CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="Virtual Brain AI", page_icon="🧠", layout="wide")

# Custom CSS for Chat Interface
st.markdown("""
<style>
    .user-msg { background-color: #e6f3ff; padding: 15px; border-radius: 15px; margin: 10px 0; text-align: right; }
    .bot-msg { background-color: #f0f2f6; padding: 15px; border-radius: 15px; margin: 10px 0; }
    .context-box { font-size: 0.8em; color: #555; background: #fffbe6; padding: 10px; border-radius: 5px; border-left: 4px solid #ffa500; }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE (Memory) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

@st.cache_resource
def init_resources():
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    # Temperature 0.3 for a balance of creativity and factual adherence
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-lite", temperature=0.3)
    return graph, embeddings, llm

graph, embeddings, llm = init_resources()

# --- HELPER: PROPERTY CLEANER ---
def clean_props(props):
    """
    Removes heavy vectors and internal IDs to save tokens.
    """
    if not props: return {}
    blacklist = ['embedding', 'vector', 'id', 'elementId']
    return {k: v for k, v in props.items() if k not in blacklist}

# --- THE RETRIEVAL ENGINE ---
def retrieve_context(query):
    # 1. VECTOR SEARCH (Find relevant starting points)
    # We fetch 'properties(node)' to get tags, priority, status
    vector_query = """
    CALL db.index.vector.queryNodes('virtual_mind_index', 4, $embedding)
    YIELD node, score
    RETURN node.name AS name, 
           labels(node) AS labels, 
           node.full_text AS text, 
           properties(node) AS props, 
           score
    """
    
    try:
        embedding = embeddings.embed_query(query)
        vec_results = graph.query(vector_query, params={"embedding": embedding})
    except Exception as e:
        return [], [], f"Vector Error: {e}"

    graph_paths = []
    
    # 2. GRAPH TRAVERSAL (Find connections from those points)
    # We explicitly fetch relationship properties (r) and target node properties (connected)
    for item in vec_results:
        cypher_query = """
        MATCH (n:Node {name: $name})-[r]-(connected)
        RETURN type(r) AS rel_type, 
               properties(r) AS rel_props,
               connected.name AS target_name, 
               labels(connected) AS target_labels,
               properties(connected) AS target_props
        LIMIT 10
        """
        connections = graph.query(cypher_query, params={"name": item['name']})
        
        for conn in connections:
            # Clean Dictionary for Relationship Properties
            r_props = clean_props(conn['rel_props'])
            r_str = f"-[:{conn['rel_type']}]->"
            if r_props:
                r_str = f"-[:{conn['rel_type']} {json.dumps(r_props)}]->"
            
            # Clean Dictionary for Target Node Properties
            t_props = clean_props(conn['target_props'])
            t_label = conn['target_labels'][0] if conn['target_labels'] else "Node"
            
            # Final String: "(Gym) -[:REQUIRES {effort: high}]-> (Energy {level: low})"
            path_str = f"({item['name']}) {r_str} ({conn['target_name']} [{t_label}] {json.dumps(t_props)})"
            graph_paths.append(path_str)

    return vec_results, graph_paths, None

# --- UI LAYOUT ---
st.sidebar.title("🧠 Brain Interface")
if st.sidebar.button("Clear Memory"):
    st.session_state.messages = []
    st.rerun()

# Render History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "debug_context" in msg:
            with st.expander("See Neural Activity"):
                st.code(msg["debug_context"])

# Input
user_input = st.chat_input("What's on your mind?")

if user_input:
    # 1. User Message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # 2. AI Processing
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("⏳ *Accessing Knowledge Graph...*")
        
        # A. Retrieve Data
        nodes, links, err = retrieve_context(user_input)
        
        if err:
            st.error(err)
            st.stop()
            
        # B. Construct Prompt Context
        context_str = "### 1. RELEVANT MEMORIES (Vector Match):\n"
        for n in nodes:
            safe_props = clean_props(n['props'])
            context_str += f"- NODE: {n['name']} ({n['labels'][0]})\n  CONTENT: {n['text']}\n  METADATA: {json.dumps(safe_props)}\n\n"
            
        context_str += "### 2. KNOWLEDGE CONNECTIONS (Graph Match):\n"
        # Deduplicate links to save tokens
        unique_links = list(set(links))
        for link in unique_links:
            context_str += f"- {link}\n"

        # C. Conversation Memory
        # We grab the last 4 exchanges to keep context window manageable
        chat_history = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-5:]])

        # D. The Master Prompt
        system_prompt = f"""
        You are the user's Second Brain. You have direct access to their personal Knowledge Graph.
        
        GOAL:
        Answer the user's query using specific details from the retrieved data.
        
        CONTEXT FROM DATABASE:
        {context_str}
        
        CONVERSATION HISTORY:
        {chat_history}
        
        INSTRUCTIONS:
        1. **Be Specific:** Don't say "You have a task." Say "You have a High Priority task 'Buy Meds' in the Health domain."
        2. **Use Properties:** Look at the JSON metadata. If a goal has `status: "Failed"`, mention that.
        3. **Trace Connections:** If the graph shows (Task) -> (Goal), explain *why* the task matters.
        4. **Synthesize:** Combine info from Apple Notes (Context) and TickTick (Action).
        
        USER QUERY: "{user_input}"
        """
        
        # E. Generate
        response = llm.invoke(system_prompt)
        final_answer = response.content
        
        placeholder.markdown(final_answer)
        
        # F. Save to History
        st.session_state.messages.append({
            "role": "assistant", 
            "content": final_answer,
            "debug_context": context_str
        })