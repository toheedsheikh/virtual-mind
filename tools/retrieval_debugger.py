# Small Streamlit page for looking at what the retrieval step returns and how the boosts 
# change the ranking.

import streamlit as st
import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import pyperclip

# --- CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="Hybrid Retrieval Comparison", page_icon="", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .basic-result { background-color: #e3f2fd; padding: 15px; border-radius: 10px; border-left: 5px solid #1976d2; }
    .smart-result { background-color: #f3e5f5; padding: 15px; border-radius: 10px; border-left: 5px solid #7b1fa2; }
    .use-case-header { background-color: #fff3e0; padding: 15px; border-radius: 10px; border-left: 5px solid #f57f17; }
    .metric-highlight { font-weight: bold; color: #1f77b4; }
    .similarity-score { font-weight: bold; color: #1f77b4; }
    .priority-high { background-color: #ffebee; }
    .priority-medium { background-color: #fff9c4; }
    .priority-low { background-color: #e8f5e9; }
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
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", output_dimensionality=768)
    return graph, embeddings

graph, embeddings = init_resources()

# --- HELPER: PROPERTY CLEANER ---
def clean_props(props):
    """Removes heavy vectors and internal IDs to save tokens."""
    if not props:
        return {}
    blacklist = ['embedding', 'vector', 'id', 'elementId', 'full_text']
    return {k: v for k, v in props.items() if k not in blacklist}

# --- BASIC VECTOR SEARCH (retrieval_testing.py approach) ---
def basic_vector_search(query, top_k=5):
    """
    Basic vector similarity search - semantic similarity only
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

# --- SMART MULTI-SIGNAL RETRIEVAL ---
def smart_retrieval(query, top_k=5, context_filters=None):
    """
    Smart retrieval that considers:
    - Vector similarity (baseline)
    - Priority (for priority queries)
    - Status (active/completed)
    - Sentiment/Content type (motivational, passive, etc.)
    - Properties matching query intent
    """
    
    if context_filters is None:
        context_filters = {}
    
    # Base vector search
    vector_query = """
    CALL db.index.vector.queryNodes('virtual_mind_index', $top_k_extended, $embedding)
    YIELD node, score
    RETURN node.name AS name, 
           labels(node) AS labels, 
           node.full_text AS text, 
           properties(node) AS props, 
           score,
           node.priority AS priority,
           node.status AS status,
           node.sentiment AS sentiment,
           node.energy_level AS energy_level,
           node.medium AS medium,
           node.type AS node_type
    """
    
    try:
        embedding = embeddings.embed_query(query)
        # Fetch more results to allow for filtering
        extended_k = int(top_k * 2.5)
        
        results = graph.query(vector_query, params={"embedding": embedding, "top_k_extended": extended_k})
        
        # Apply context filters
        filtered = []
        for node in results:
            score = node['score']
            boost = 1.0
            reason = []
            
            # FILTER 1: Priority boost
            if context_filters.get('priority_filter'):
                if node['priority'] == 'high':
                    boost *= 1.5
                    reason.append("high_priority")
                elif node['priority'] == 'medium':
                    boost *= 1.1
            
            # FILTER 2: Status filter (active only for priority queries)
            if context_filters.get('status_filter') == 'active':
                if node['status'] != 'active':
                    continue
                reason.append("active_status")
            
            # FILTER 3: Energy level filter (for "feeling lazy")
            if context_filters.get('energy_level'):
                node_energy = node.get('energy_level', 'medium')
                if context_filters.get('energy_level') == 'low':
                    # Prefer low/passive content
                    if node_energy in ['low', 'passive']:
                        boost *= 1.3
                        reason.append("low_energy_match")
                    elif node_energy in ['high', 'active']:
                        boost *= 0.6
                        reason.append("high_energy_filtered")
            
            # FILTER 4: Medium/Type filter (for recommendations)
            if context_filters.get('content_type'):
                content_types = context_filters.get('content_type')
                if isinstance(content_types, list):
                    if node['medium'] in content_types or node['node_type'] in content_types:
                        boost *= 1.2
                        reason.append(f"matching_type_{node['medium'] or node['node_type']}")
            
            # FILTER 5: Sentiment filter (for emotional queries)
            if context_filters.get('sentiment'):
                if node['sentiment'] == context_filters.get('sentiment'):
                    boost *= 1.4
                    reason.append(f"sentiment_{node['sentiment']}")
            
            # Calculate boosted score
            boosted_score = score * boost
            
            filtered.append({
                **node,
                'score': score,
                'boosted_score': boosted_score,
                'boost_factor': boost,
                'boost_reason': ', '.join(reason) if reason else 'baseline'
            })
        
        # Sort by boosted score and return top-k
        filtered.sort(key=lambda x: x['boosted_score'], reverse=True)
        return filtered[:top_k], None
        
    except Exception as e:
        return [], f"Smart Retrieval Error: {str(e)}"

# --- GET K-NEIGHBORS FOR A NODE ---
def get_k_neighbors(node_name, k=10):
    """
    Retrieves k neighbors (connected nodes) for a given node.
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
st.title("Basic vs. Smart Retrieval Comparison")
st.markdown("Compare vector-only retrieval vs. context-aware multi-signal retrieval")

# Use Case Selection
st.header("Use Case Presets")

col1, col2, col3, col4 = st.columns(4)

use_case = None

with col1:
    if st.button("I'm Hungry"):
        use_case = "hungry"
        st.session_state.query = "what should I cook, recipes with ingredients I have"

with col2:
    if st.button("Feeling Lazy"):
        use_case = "lazy"
        st.session_state.query = "what should I do, passive, low energy content"

with col3:
    if st.button("Priority Focus"):
        use_case = "priority"
        st.session_state.query = "what is the most important thing to work on right now"

with col4:
    if st.button("Feeling Down"):
        use_case = "emotional"
        st.session_state.query = "motivational, why should I keep going, memories of success"

st.markdown("---")

# Sidebar Controls
with st.sidebar:
    st.header("Configuration")
    top_k = st.slider("Number of Retrieved Nodes", min_value=1, max_value=20, value=5)
    k_neighbors = st.slider("Number of Neighbors per Node", min_value=1, max_value=50, value=5)
    show_boosting = st.checkbox("Show Boosting Details", value=True)
    
    st.markdown("---")
    st.markdown("**Use Case Guide:**")
    st.markdown("""
    - **Hungry:** Filters for recipes, considers ingredients
    - **Lazy:** Low energy content (movies, music, passive)
    - **Priority:** High priority tasks, active status
    - **Emotional:** Motivational content, specific sentiment
    """)

# Main Query Input
st.header("Query Input")

if 'query' not in st.session_state:
    st.session_state.query = ""

query = st.text_area(
    "Enter your query (or use preset above):",
    value=st.session_state.query,
    placeholder="e.g., 'what should I work on?'"
)

if query:
    st.markdown("---")
    
    # Determine context filters based on use case
    context_filters = {}
    use_case_info = ""
    
    if "hungry" in query.lower() or "cook" in query.lower() or "recipe" in query.lower():
        context_filters = {
            'content_type': ['Recipe', 'Ingredient', 'Food'],
            'energy_level': 'medium'
        }
        use_case_info = "**Use Case: Food/Recipe Search** - Filtering for recipes and ingredients, medium energy level"
    
    elif "lazy" in query.lower() or "passive" in query.lower() or "low energy" in query.lower():
        context_filters = {
            'energy_level': 'low',
            'content_type': ['Movie', 'Song', 'Podcast', 'Video']
        }
        use_case_info = "**Use Case: Low Energy Content** - Filtering for passive, low-energy entertainment"
    
    elif "important" in query.lower() or "priority" in query.lower() or "work on" in query.lower():
        context_filters = {
            'priority_filter': True,
            'status_filter': 'active'
        }
        use_case_info = "**Use Case: Priority-Based** - Filtering for high-priority active tasks"
    
    elif "down" in query.lower() or "feel low" in query.lower() or "motivat" in query.lower():
        context_filters = {
            'sentiment': 'motivational',
            'content_type': ['Insight', 'Memory', 'Quote']
        }
        use_case_info = "**Use Case: Emotional Support** - Filtering for motivational and inspirational content"
    
    if use_case_info:
        st.info(use_case_info)
    
    col1, col2 = st.columns(2)
    
    # --- BASIC RETRIEVAL (LEFT COLUMN) ---
    with col1:
        st.subheader("Basic Vector Search")
        st.markdown("*Semantic similarity only - no context filters*")
        
        with st.spinner("Performing basic vector search..."):
            basic_nodes, basic_error = basic_vector_search(query, top_k=top_k)
        
        if basic_error:
            st.error(basic_error)
        elif not basic_nodes:
            st.warning("No nodes found")
        else:
            # Metrics
            st.markdown("**Metrics:**")
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("Nodes", len(basic_nodes))
            with metric_col2:
                avg_score = sum(n['score'] for n in basic_nodes) / len(basic_nodes)
                st.metric("Avg Score", f"{avg_score:.4f}")
            with metric_col3:
                max_score = max(n['score'] for n in basic_nodes)
                st.metric("Max Score", f"{max_score:.4f}")
            
            # Results
            st.markdown("---")
            st.markdown("**Results:**")
            
            basic_results = []
            for idx, node in enumerate(basic_nodes, 1):
                with st.container():
                    col_name, col_score = st.columns([3, 1])
                    with col_name:
                        st.markdown(f"**{idx}. {node['name']}**")
                    with col_score:
                        st.markdown(f"<span class='similarity-score'>{node['score']:.4f}</span>", unsafe_allow_html=True)
                    
                    st.markdown(f"*{', '.join(node['labels'])}*")
                    
                    with st.expander("Details"):
                        st.markdown(f"**Text:** {node['text'][:200] if node['text'] else 'N/A'}...")
                        clean_props_data = clean_props(node['props'])
                        if clean_props_data:
                            st.json(clean_props_data)
                    
                    basic_results.append({
                        "Rank": idx,
                        "Name": node['name'],
                        "Labels": ', '.join(node['labels']),
                        "Score": f"{node['score']:.4f}"
                    })
                
                st.markdown("---")
            
            # Export basic results
            if st.button("Copy Basic Results", key="copy_basic"):
                basic_df = pd.DataFrame(basic_results)
                csv = basic_df.to_csv(index=False)
                try:
                    pyperclip.copy(csv)
                    st.success("Copied!")
                except:
                    st.error("Failed to copy")
    
    # --- SMART RETRIEVAL (RIGHT COLUMN) ---
    with col2:
        st.subheader("Smart Multi-Signal Retrieval")
        if context_filters:
            st.markdown(f"*Context-aware with filters*")
            with st.expander("View Applied Filters"):
                st.json(context_filters)
        else:
            st.markdown("*No context filters applied (generic query)*")
        
        with st.spinner("Performing smart retrieval..."):
            smart_nodes, smart_error = smart_retrieval(query, top_k=top_k, context_filters=context_filters)
        
        if smart_error:
            st.error(smart_error)
        elif not smart_nodes:
            st.warning("No nodes found")
        else:
            # Metrics
            st.markdown("**Metrics:**")
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("Nodes", len(smart_nodes))
            with metric_col2:
                avg_score = sum(n['boosted_score'] for n in smart_nodes) / len(smart_nodes)
                st.metric("Avg Boosted Score", f"{avg_score:.4f}")
            with metric_col3:
                max_score = max(n['boosted_score'] for n in smart_nodes)
                st.metric("Max Boosted Score", f"{max_score:.4f}")
            
            # Results
            st.markdown("---")
            st.markdown("**Results:**")
            
            smart_results = []
            for idx, node in enumerate(smart_nodes, 1):
                with st.container():
                    col_name, col_score = st.columns([3, 1])
                    with col_name:
                        st.markdown(f"**{idx}. {node['name']}**")
                    with col_score:
                        st.markdown(f"<span class='similarity-score'>{node['boosted_score']:.4f}</span>", unsafe_allow_html=True)
                    
                    st.markdown(f"*{', '.join(node['labels'])}*")
                    
                    if show_boosting:
                        col_vector, col_boosted = st.columns(2)
                        with col_vector:
                            st.markdown(f"**Vector Score:** {node['score']:.4f}")
                        with col_boosted:
                            st.markdown(f"**Boost Factor:** {node['boost_factor']:.2f}x")
                        st.markdown(f"**Reason:** {node['boost_reason']}")
                    
                    with st.expander("Details"):
                        st.markdown(f"**Text:** {node['text'][:200] if node['text'] else 'N/A'}...")
                        st.markdown(f"**Priority:** {node['priority']}")
                        st.markdown(f"**Status:** {node['status']}")
                        st.markdown(f"**Sentiment:** {node['sentiment']}")
                        clean_props_data = clean_props(node['props'])
                        if clean_props_data:
                            st.json(clean_props_data)
                    
                    smart_results.append({
                        "Rank": idx,
                        "Name": node['name'],
                        "Labels": ', '.join(node['labels']),
                        "Vector Score": f"{node['score']:.4f}",
                        "Boosted Score": f"{node['boosted_score']:.4f}",
                        "Boost": f"{node['boost_factor']:.2f}x",
                        "Reason": node['boost_reason']
                    })
                
                st.markdown("---")
            
            # Export smart results
            if st.button("Copy Smart Results", key="copy_smart"):
                smart_df = pd.DataFrame(smart_results)
                csv = smart_df.to_csv(index=False)
                try:
                    pyperclip.copy(csv)
                    st.success("Copied!")
                except:
                    st.error("Failed to copy")
    
    # --- COMPARISON SUMMARY ---
    st.markdown("---")
    st.header("Comparison Analysis")
    
    comp_col1, comp_col2, comp_col3 = st.columns(3)
    
    with comp_col1:
        if len(basic_nodes) > 0 and len(smart_nodes) > 0:
            # Check if top result changed
            if basic_nodes[0]['name'] == smart_nodes[0]['name']:
                st.info("**Same Top Result**")
            else:
                st.warning("**Top Result Changed**")
                st.markdown(f"- Basic: {basic_nodes[0]['name']}")
                st.markdown(f"- Smart: {smart_nodes[0]['name']}")
    
    with comp_col2:
        if context_filters:
            st.success("**Filters Applied**")
            st.markdown(f"*{len(context_filters)} filter(s) active*")
        else:
            st.info("**No Filters**")
            st.markdown("*Generic query detected*")
    
    with comp_col3:
        if len(smart_nodes) > 0:
            avg_boost = sum(n['boost_factor'] for n in smart_nodes) / len(smart_nodes)
            st.metric("Avg Boost Factor", f"{avg_boost:.2f}x")
    
    # Side-by-side comparison table
    st.markdown("---")
    st.subheader("Side-by-Side Comparison Table")
    
    comparison_data = []
    max_results = max(len(basic_nodes), len(smart_nodes))
    
    for i in range(max_results):
        row = {"Rank": i + 1}
        
        if i < len(basic_nodes):
            row["Basic Result"] = basic_nodes[i]['name']
            row["Basic Score"] = f"{basic_nodes[i]['score']:.4f}"
        else:
            row["Basic Result"] = "—"
            row["Basic Score"] = "—"
        
        if i < len(smart_nodes):
            row["Smart Result"] = smart_nodes[i]['name']
            row["Smart Score"] = f"{smart_nodes[i]['boosted_score']:.4f}"
            row["Boost Reason"] = smart_nodes[i]['boost_reason']
        else:
            row["Smart Result"] = "—"
            row["Smart Score"] = "—"
            row["Boost Reason"] = "—"
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # Export comparison
    if st.button("Download Comparison CSV"):
        csv = comparison_df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"retrieval_comparison_{query[:20].replace(' ', '_')}.csv",
            mime="text/csv"
        )

else:
    st.info("Enter a query or select a use case to compare retrieval methods")
