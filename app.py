import streamlit as st
import os
from dotenv import load_dotenv
# Try new import, fall back to community if needed
try:
    from langchain_neo4j import Neo4jGraph, Neo4jVector
except ImportError:
    from langchain_community.graphs import Neo4jGraph
    from langchain_community.vectorstores import Neo4jVector

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --- CONFIGURATION ---
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not all([GOOGLE_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    st.error("❌ Missing API Keys in .env file.")
    st.stop()

# --- PAGE SETUP ---
st.set_page_config(page_title="Virtual Mind Test", layout="wide")
st.title("🧠 Virtual Mind: Local Test Unit")

# --- INITIALIZE BRAIN ---
@st.cache_resource
def get_brain_components():
    print("🔌 Connecting to Neo4j...")
    
    # 1. Embeddings (The Eyes)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    # 2. Vector Store (The Memory Access)
    # This connects to the Unified Graph we just built
    # Note: We use the 'inbox_index' we created, or create a new one for 'Document' if that's what we want.
    # The ingestion script created 'inbox_index' for 'Inbox' nodes.
    # But the ingestion script also created 'Document' nodes (via LLMGraphTransformer) which might not have a vector index yet?
    # Wait, LLMGraphTransformer creates nodes with 'embedding' property? 
    # Actually, the ingestion script:
    # Lane A: graph.add_graph_documents -> creates nodes. Does it create embeddings? 
    # The script had: `embedding = self.generate_embedding(json.dumps(props))` in the manual `_ingest_graph_data` (which was replaced by LLMGraphTransformer).
    # The LLMGraphTransformer usage: `graph.add_graph_documents`
    # We need to be careful about what we are retrieving.
    # The user's script says `index_name="vector_index"` and `node_label="Document"`.
    # Our ingestion script used `index_name="inbox_index"` for `Inbox` nodes.
    # And `graph.add_graph_documents` for Lane A.
    # We might need to create a vector index for the graph nodes if we want to search them via vector store.
    # OR we just search the 'Inbox' for now?
    # Let's try to target 'Document' nodes if they exist (from ingestion) or 'Inbox'.
    # For now, let's stick to user's request but maybe fallback or use existing index.
    
    # Let's try to use the existing 'inbox_index' for now as a test, or create a new one on the fly.
    # The user code uses `index_name="vector_index"`. Neo4jVector will try to create it if missing.
    
    vector_store = Neo4jVector.from_existing_graph(
        embedding=embeddings,
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        index_name="vector_index", 
        node_label="Document", # Looks at the Source Docs first (most reliable)
        text_node_properties=["text", "page_content"], # 'text' or 'page_content' usually
        embedding_node_property="embedding"
    )
    
    # 3. The LLM (The Voice)
    # Using gemini-2.0-flash as established
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    
    return vector_store, llm

try:
    vector_store, llm = get_brain_components()
except Exception as e:
    st.error(f"Failed to initialize brain: {e}")
    st.stop()

# --- THE CHAT LOGIC ---

# Custom Prompt to force "Digital Twin" behavior
template = """
You are the "Virtual Mind" of the user. You have access to their personal Knowledge Graph.
Use the following context (retrieved from their Tasks, Journals, and Principles) to answer the question.

RULES:
1. If the context contains a 'Principle' (e.g., "Don't be twitchy"), prioritize it.
2. If the context contains a 'Metric' (e.g., "Weight 75kg"), use the specific number.
3. Be direct. Do not say "According to the documents." Say "My principle is..." or "I have a task to..."
4. If you don't know, say "This isn't in my memory yet."

Context:
{context}

Question:
{question}

Answer:
"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(search_kwargs={'k': 5}), # Retrieve top 5 nodes
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
    return_source_documents=True # CRITICAL: Lets us see what it found
)

# --- UI INTERFACE ---

# Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for "Under the Hood" Stats
with st.sidebar:
    st.header("Graph Vitals")
    if st.button("Check Node Counts"):
        try:
            graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD)
            result = graph.query("MATCH (n) RETURN labels(n) as Label, count(*) as Count ORDER BY Count DESC")
            st.dataframe(result)
        except Exception as e:
            st.error(f"Error querying graph: {e}")

# Display Chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # If there are debug details (source docs), show them in an expander
        if "sources" in message:
            with st.expander("🔍 See what the Brain retrieved"):
                for i, doc in enumerate(message["sources"]):
                    st.caption(f"**Source {i+1} ({doc.metadata.get('type', 'Unknown')}):**")
                    st.text(doc.page_content[:300] + "...")

# Input
if prompt := st.chat_input("Ask your mind..."):
    # 1. User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. AI Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = qa_chain.invoke({"query": prompt})
                answer = response["result"]
                sources = response["source_documents"]
                
                st.markdown(answer)
                
                # Show sources immediately for debugging
                with st.expander("🔍 Debug: Retrieved Context"):
                    for doc in sources:
                        st.info(f"📄 {doc.page_content[:200]}...")
                
                # 3. Save History
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            except Exception as e:
                st.error(f"Error generating response: {e}")
