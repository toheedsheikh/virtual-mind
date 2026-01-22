import streamlit as st
import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="Retrieval Testing Suite", page_icon="🔍", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .similarity-score { font-weight: bold; color: #1f77b4; }
    .node-card { background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin: 10px 0; border-left: 5px solid #1f77b4; }
    .neighbor-card { background-color: #fff9e6; padding: 10px; border-radius: 5px; margin: 5px 0; border-left: 3px solid #ff9800; }
    .metric-table { font-size: 0.9em; }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZE RESOURCES ---
@st.cache_resource
def init_resources():
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    return graph, embeddings

graph, embeddings = init_resources()

# --- HELPER: PROPERTY CLEANER ---
def clean_props(props):
    """Removes heavy vectors and internal IDs to save tokens."""
    if not props:
        return {}
    blacklist = ['embedding', 'vector', 'id', 'elementId', 'full_text']
    return {k: v for k, v in props.items() if k not in blacklist}

# --- VECTOR SIMILARITY SEARCH ---
def vector_search(query, top_k=5):
    """
    Performs vector similarity search on knowledge graph.
    Returns nodes with similarity scores.
    """
    vector_query = """
    CALL db.index.vector.queryNodes('virtual_mind_index', $top_k, $embedding)
    YIELD node, score
    RETURN node.name AS name, 
           labels(node) AS labels, 
           node.full_text AS text, 
           properties(node) AS props, 
           score
    ORDER BY score DESC
    """
    
    try:
        embedding = embeddings.embed_query(query)
        results = graph.query(vector_query, params={"embedding": embedding, "top_k": top_k})
        return results, None
    except Exception as e:
        return [], f"Vector Search Error: {str(e)}"

# --- GET K-NEIGHBORS FOR A NODE ---
def get_k_neighbors(node_name, k=10):
    """
    Retrieves k neighbors (connected nodes) for a given node.
    Returns relationship information and neighbor details.
    """
    neighbor_query = """
    MATCH (n:Node {name: $name})-[r]-(neighbor)
    RETURN type(r) AS rel_type, 
           properties(r) AS rel_props,
           neighbor.name AS neighbor_name, 
           labels(neighbor) AS neighbor_labels,
           properties(neighbor) AS neighbor_props
    LIMIT $k
    """
    
    try:
        neighbors = graph.query(neighbor_query, params={"name": node_name, "k": k})
        return neighbors, None
    except Exception as e:
        return [], f"Neighbor Retrieval Error: {str(e)}"

# --- UI LAYOUT ---
st.title("🔍 Retrieval Testing Suite")
st.markdown("Test the vector similarity search accuracy and graph neighbor retrieval")

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Configuration")
    top_k = st.slider("Number of Retrieved Nodes (Top-K)", min_value=1, max_value=20, value=5)
    k_neighbors = st.slider("Number of Neighbors per Node", min_value=1, max_value=50, value=10)
    
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("""
    1. Enter a query
    2. System finds similar nodes using vector search
    3. For each node, retrieves k neighbors from graph
    4. Displays similarity scores and relationships
    """)

# Main Query Input
st.header("Query Input")
query = st.text_input(
    "Enter your query:",
    placeholder="e.g., 'What tasks do I have?', 'clothing items', 'health goals'"
)

if query:
    st.markdown("---")
    
    # Perform Vector Search
    st.header("📊 Vector Similarity Results")
    with st.spinner("🔄 Performing vector search..."):
        nodes, error = vector_search(query, top_k=top_k)
    
    if error:
        st.error(error)
    else:
        if not nodes:
            st.warning("No nodes found matching the query.")
        else:
            # Display Summary Metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Nodes Retrieved", len(nodes))
            with col2:
                if nodes:
                    avg_score = sum(n['score'] for n in nodes) / len(nodes)
                    st.metric("Avg Similarity Score", f"{avg_score:.4f}")
            with col3:
                if nodes:
                    max_score = max(n['score'] for n in nodes)
                    st.metric("Max Similarity Score", f"{max_score:.4f}")
            
            st.markdown("---")
            
            # Display Detailed Results
            st.subheader("Detailed Results with K-Neighbors")
            
            # Create structured output with tabs
            result_data = []
            
            for idx, node in enumerate(nodes, 1):
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown(f"### 🎯 Result #{idx}: {node['name']}")
                    with col2:
                        st.markdown(f"<p class='similarity-score'>Score: {node['score']:.4f}</p>", unsafe_allow_html=True)
                    
                    # Node Details
                    node_info_col1, node_info_col2, node_info_col3 = st.columns(3)
                    
                    with node_info_col1:
                        st.markdown(f"**Labels:** {', '.join(node['labels'])}")
                    with node_info_col2:
                        st.markdown(f"**Similarity:** {node['score']:.4%}")
                    with node_info_col3:
                        st.markdown(f"**Content Length:** {len(node['text']) if node['text'] else 0} chars")
                    
                    # Node Content
                    with st.expander("📝 Node Content & Properties"):
                        st.markdown("**Full Text:**")
                        st.write(node['text'] if node['text'] else "*No text content*")
                        
                        st.markdown("**Node Properties:**")
                        clean_node_props = clean_props(node['props'])
                        if clean_node_props:
                            st.json(clean_node_props)
                        else:
                            st.write("*No additional properties*")
                    
                    # K-Neighbors
                    with st.spinner(f"⏳ Retrieving neighbors for {node['name']}..."):
                        neighbors, neighbor_error = get_k_neighbors(node['name'], k=k_neighbors)
                    
                    with st.expander(f"🔗 K-Neighbors ({len(neighbors)} found)", expanded=False):
                        if neighbor_error:
                            st.error(neighbor_error)
                        elif not neighbors:
                            st.info("No neighbors found for this node.")
                        else:
                            # Create neighbor dataframe for better visualization
                            neighbor_records = []
                            for neighbor in neighbors:
                                neighbor_records.append({
                                    "Relationship": neighbor['rel_type'],
                                    "Target Node": neighbor['neighbor_name'],
                                    "Target Labels": ', '.join(neighbor['neighbor_labels']),
                                    "Rel Properties": json.dumps(clean_props(neighbor['rel_props'])) if clean_props(neighbor['rel_props']) else "{}",
                                    "Target Properties": json.dumps(clean_props(neighbor['neighbor_props'])) if clean_props(neighbor['neighbor_props']) else "{}"
                                })
                            
                            neighbor_df = pd.DataFrame(neighbor_records)
                            st.dataframe(neighbor_df, use_container_width=True, hide_index=True)
                            
                            # Show detailed view
                            for i, neighbor in enumerate(neighbors[:5], 1):  # Show first 5 in detail
                                st.markdown(f"**Neighbor {i}:**")
                                st.markdown(f"- **Relationship Type:** `{neighbor['rel_type']}`")
                                st.markdown(f"- **Target Node:** `{neighbor['neighbor_name']}`")
                                st.markdown(f"- **Target Labels:** {', '.join(neighbor['neighbor_labels'])}")
                                rel_props = clean_props(neighbor['rel_props'])
                                if rel_props:
                                    st.markdown(f"- **Relationship Props:** `{json.dumps(rel_props)}`")
                                target_props = clean_props(neighbor['neighbor_props'])
                                if target_props:
                                    st.markdown(f"- **Target Props:** `{json.dumps(target_props)}`")
                                st.markdown("---")
                    
                    # Add to structured output
                    result_data.append({
                        "Rank": idx,
                        "Node Name": node['name'],
                        "Labels": ', '.join(node['labels']),
                        "Similarity Score": f"{node['score']:.4f}",
                        "Neighbors Count": len(neighbors),
                        "Content Length": len(node['text']) if node['text'] else 0
                    })
                    
                    st.markdown("---")
            
            # Export Results
            st.markdown("---")
            st.subheader("📥 Export Results")
            
            # Create exportable dataframe
            export_df = pd.DataFrame(result_data)
            
            col1, col2 = st.columns(2)
            with col1:
                csv = export_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv,
                    file_name=f"retrieval_results_{query.replace(' ', '_')}.csv",
                    mime="text/csv"
                )
            
            with col2:
                json_data = json.dumps([{
                    **node,
                    "rank": idx,
                    "neighbors": get_k_neighbors(node['name'], k=k_neighbors)[0]
                } for idx, node in enumerate(nodes, 1)], indent=2, default=str)
                st.download_button(
                    label="📥 Download as JSON",
                    data=json_data,
                    file_name=f"retrieval_results_{query.replace(' ', '_')}.json",
                    mime="application/json"
                )
            
            # Show summary table
            st.subheader("📋 Summary Table")
            st.dataframe(export_df, use_container_width=True, hide_index=True)

else:
    st.info("👈 Enter a query to begin testing the retrieval system")
