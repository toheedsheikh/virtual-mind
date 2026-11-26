# Streamlit chat over the graph. Detects what kind of question it is, retrieves by vector 
# similarity, boosts results by priority/status/energy, expands through graph neighbours 
# and then asks Gemini.

import streamlit as st
import os
import json
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# --- CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="Virtual Mind", layout="wide")

# Custom CSS for Chat Interface
st.markdown("""
<style>
    .user-msg { background-color: #e6f3ff; padding: 15px; border-radius: 15px; margin: 10px 0; }
    .bot-msg { background-color: #f0f2f6; padding: 15px; border-radius: 15px; margin: 10px 0; }
    .context-box { font-size: 0.85em; color: #333; background: #fffbe6; padding: 10px; border-radius: 5px; border-left: 4px solid #ffa500; margin: 5px 0; }
    .retrieval-stat { background: #e3f2fd; padding: 8px; border-radius: 5px; font-size: 0.85em; }
    .priority-high { color: #d32f2f; font-weight: bold; }
    .priority-medium { color: #f57f17; font-weight: bold; }
    .priority-low { color: #388e3c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE (Memory) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieval_stats" not in st.session_state:
    st.session_state.retrieval_stats = []

@st.cache_resource
def init_resources():
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD")
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)
    return graph, embeddings, llm

graph, embeddings, llm = init_resources()

# --- HELPERS ---
def clean_props(props):
    """Remove heavy vectors and internal IDs to save tokens."""
    if not props:
        return {}
    blacklist = ['embedding', 'vector', 'id', 'elementId', 'full_text', 'semantic_text']
    return {k: v for k, v in props.items() if k not in blacklist}

def detect_intent(query: str) -> dict:
    """
    Parse query to detect user intent and return context filters.
    Returns a dict with detected filters and boosting rules.
    """
    query_lower = query.lower()
    intent = {
        'filters': {},
        'intent_type': 'generic',
        'explanation': 'Generic query - baseline vector search'
    }
    
    # INTENT 1: Food/Recipe Query
    if any(word in query_lower for word in ['hungry', 'cook', 'recipe', 'ingredient', 'eat', 'food']):
        intent['intent_type'] = 'food'
        intent['filters'] = {
            'content_type': ['Recipe', 'Ingredient', 'Food'],
            'energy_level': 'medium'
        }
        intent['explanation'] = 'Detecting food query - searching for recipes and ingredients'
    
    # INTENT 2: Low-Energy Content Query
    elif any(word in query_lower for word in ['lazy', 'tired', 'passive', 'relax', 'chill', 'bored']):
        intent['intent_type'] = 'leisure'
        intent['filters'] = {
            'energy_level': 'low',
            'content_type': ['Movie', 'Song', 'Podcast', 'Video', 'Article']
        }
        intent['explanation'] = 'Detecting low-energy query - finding passive content'
    
    # INTENT 3: Priority/Urgency Query
    elif any(word in query_lower for word in ['important', 'priority', 'urgent', 'critical', 'work on', 'should i', 'what to', 'next']):
        intent['intent_type'] = 'priority'
        intent['filters'] = {
            'priority_filter': True,
            'status_filter': 'active'
        }
        intent['explanation'] = 'Detecting priority query - ranking by importance and status'
    
    # INTENT 4: Emotional/Support Query
    elif any(word in query_lower for word in ['feel', 'down', 'sad', 'motivat', 'why', 'believe', 'memory', 'remember']):
        intent['intent_type'] = 'emotional'
        intent['filters'] = {
            'sentiment': 'motivational',
            'content_type': ['Insight', 'Memory', 'Quote', 'Concept']
        }
        intent['explanation'] = 'Detecting emotional query - finding motivational and wisdom content'
    
    return intent

def smart_retrieval(query: str, top_k: int = 5) -> tuple:
    """
    Advanced multi-signal retrieval that considers:
    - Vector similarity (baseline)
    - Priority (for priority queries)
    - Status (active/completed)
    - Sentiment/Content type (for emotional queries)
    - Energy level (for leisure queries)
    """
    
    # Detect intent and get context filters
    intent = detect_intent(query)
    context_filters = intent['filters']
    
    # Base vector search - fetch extended results for filtering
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
           node.medium AS medium,
           node.type AS node_type
    """
    
    try:
        embedding = embeddings.embed_query(query)
        extended_k = int(top_k * 2.5)
        results = graph.query(vector_query, params={"embedding": embedding, "top_k_extended": extended_k})
    except Exception as e:
        return [], intent, f"Retrieval Error: {str(e)}"
    
    # Apply multi-signal boosting
    filtered = []
    for node in results:
        score = node['score']
        boost = 1.0
        boost_reasons = []
        
        # FILTER 1: Priority boost
        if context_filters.get('priority_filter'):
            if node['priority'] == 'high' or node['priority'] == 5 or node['priority'] == 4:
                boost *= 1.6
                boost_reasons.append("high_priority")
            elif node['priority'] == 'medium' or node['priority'] == 3 or node['priority'] == 2:
                boost *= 1.2
                boost_reasons.append("medium_priority")
        
        # FILTER 2: Status filter
        if context_filters.get('status_filter') == 'active':
            if node['status'] == 'active' or node['status'] == 'Active':
                boost *= 1.3
                boost_reasons.append("active_status")
            else:
                continue  # Skip non-active items
        
        # FILTER 3: Energy level filter (based on content type as proxy)
        if context_filters.get('energy_level'):
            node_medium = str(node.get('medium', '')).lower()
            target_energy = context_filters.get('energy_level').lower()
            
            if target_energy == 'low':
                # Low energy: prefer Movies, Songs, Podcasts, Videos, Articles
                low_energy_types = ['movie', 'song', 'podcast', 'video', 'article', 'book']
                if any(le_type in node_medium for le_type in low_energy_types):
                    boost *= 1.4
                    boost_reasons.append("low_energy_content")
                # Deprioritize tasks and projects
                if any(high_type in node_medium for high_type in ['task', 'project', 'goal']):
                    boost *= 0.5
                    boost_reasons.append("filtered_high_energy")
        
        # FILTER 4: Content type filter
        if context_filters.get('content_type'):
            content_types = context_filters.get('content_type')
            node_medium = str(node.get('medium', '')).lower()
            node_type = str(node.get('node_type', '')).lower()
            
            for ct in content_types:
                if ct.lower() in node_medium or ct.lower() in node_type:
                    boost *= 1.35
                    boost_reasons.append(f"type_match_{ct}")
                    break
        
        # FILTER 5: Sentiment filter
        if context_filters.get('sentiment'):
            node_sentiment = str(node.get('sentiment', '')).lower()
            target_sentiment = context_filters.get('sentiment').lower()
            
            if target_sentiment in node_sentiment:
                boost *= 1.5
                boost_reasons.append(f"sentiment_match")
        
        # Calculate boosted score
        boosted_score = score * boost
        
        filtered.append({
            **node,
            'score': score,
            'boosted_score': boosted_score,
            'boost_factor': boost,
            'boost_reasons': boost_reasons if boost_reasons else ['baseline']
        })
    
    # Sort by boosted score and return top-k
    filtered.sort(key=lambda x: x['boosted_score'], reverse=True)
    return filtered[:top_k], intent, None

def expand_with_graph(node_name: str, limit: int = 15) -> list:
    """
    Expands a node with its graph neighbors.
    Uses dynamic aperture: Containers (Collection, Area, etc.) get more neighbors.
    """
    neighbor_query = """
    MATCH (n:Node {name: $name})-[r]-(connected)
    RETURN type(r) AS rel_type, 
           properties(r) AS rel_props,
           connected.name AS target_name, 
           labels(connected) AS target_labels,
           properties(connected) AS target_props
    LIMIT $limit
    """
    
    try:
        neighbors = graph.query(neighbor_query, params={"name": node_name, "limit": limit})
        return neighbors
    except Exception as e:
        st.warning(f"Graph expansion error for {node_name}: {e}")
        return []

def format_context_for_llm(nodes: list, intent: dict) -> str:
    """
    Formats retrieved nodes into a structured prompt for the LLM.
    Includes node properties, relationships, and retrieval reasoning.
    """
    
    context = f"""### RETRIEVAL CONTEXT

**Query Intent:** {intent['explanation']}
**Applied Filters:** {json.dumps(intent['filters']) if intent['filters'] else 'None (generic search)'}

---

### RETRIEVED MEMORIES (Ranked by Relevance)

"""
    
    for idx, node in enumerate(nodes, 1):
        # Node header
        context += f"**[{idx}] {node['name']}**\n"
        context += f"  *Labels:* {', '.join(node['labels'])}\n"
        context += f"  *Relevance Score:* {node['boosted_score']:.4f} (base: {node['score']:.4f}, boost: {node['boost_factor']:.2f}x)\n"
        context += f"  *Boost Reasons:* {', '.join(node['boost_reasons'])}\n"
        
        # Node properties
        clean_node_props = clean_props(node['props'])
        if clean_node_props:
            context += f"  *Properties:* "
            props_display = []
            for k, v in list(clean_node_props.items())[:5]:  # Limit to top 5 properties
                props_display.append(f"{k}={v}")
            context += ", ".join(props_display)
            if len(clean_node_props) > 5:
                context += f", ... +{len(clean_node_props) - 5} more"
            context += "\n"
        
        # Node content
        if node['text']:
            content_preview = node['text'][:300] + ("..." if len(node['text']) > 300 else "")
            context += f"  *Content:* {content_preview}\n"
        
        context += "\n"
    
    return context

def generate_response(user_query: str, nodes: list, intent: dict, conversation_history: list) -> str:
    """
    Generates final response using advanced LLM prompting with reasoning.
    """
    
    # Build context
    context_str = format_context_for_llm(nodes, intent)
    
    # Build conversation memory (last 6 exchanges to stay in token budget)
    chat_history = ""
    if conversation_history:
        chat_history = "### CONVERSATION HISTORY\n\n"
        for msg in conversation_history[-6:]:
            role_label = "YOU" if msg['role'] == 'user' else "BRAIN"
            chat_history += f"**{role_label}:** {msg['content'][:200]}\n\n"
    
    # Master system prompt
    system_prompt = f"""
You are the user's Virtual Brain - their personal AI-powered knowledge assistant.
You have direct access to their knowledge graph containing tasks, goals, memories, recipes, insights, and more.

YOUR ROLE:
- Answer questions using SPECIFIC details from the retrieved memories
- Connect dots between related concepts when relevant
- Provide actionable insights based on their personal data
- Show reasoning grounded in what you know about them

RESPONSE GUIDELINES:
1. **Be Specific:** Don't say "You have tasks." Say "You have 3 high-priority tasks: Build AI Agent (deadline Feb 15), Implement RAG, and Fix Schema Compliance."
2. **Use Properties:** Look at priority, status, context properties. If a goal has status="Failed", mention that explicitly.
3. **Show Connections:** If the graph shows relationships between items, explain how they connect (e.g., "This task implements your goal of...")
4. **Honor Intent:** {intent['explanation']} - Tailor your response to this detected need.
5. **For Inventory Queries:** List ALL items found. Be comprehensive.
6. **If Memory Gap:** Say "This isn't in my memory yet" when info is missing, rather than making it up.

{context_str}

{chat_history}

USER QUERY: "{user_query}"

---

Provide a thoughtful, specific response grounded in the retrieved data. Use bold and bullet points for clarity.
"""
    
    # Generate response
    response = llm.invoke(system_prompt)
    return response.content

# --- UI LAYOUT ---
st.sidebar.title("Virtual Brain v3")
st.sidebar.markdown("Production retrieval + intelligent LLM response")

if st.sidebar.button("Clear Memory"):
    st.session_state.messages = []
    st.session_state.retrieval_stats = []
    st.rerun()

# Show retrieval stats
with st.sidebar.expander("Retrieval Stats"):
    if st.session_state.retrieval_stats:
        for stat in st.session_state.retrieval_stats[-5:]:  # Show last 5
            st.markdown(f"**{stat['intent']}:** {stat['nodes_found']} nodes (boost avg: {stat['avg_boost']:.2f}x)")
    else:
        st.markdown("*No queries yet*")

st.title("Virtual Brain - Production")
st.markdown("Chat with your personal knowledge graph using intelligent retrieval")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "retrieval_context" in msg:
            with st.expander("See Retrieved Context"):
                st.markdown(msg["retrieval_context"])

# Chat input
if user_input := st.chat_input("What's on your mind? "):
    # 1. User message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # 2. AI Processing
    with st.chat_message("assistant"):
        with st.spinner("Accessing Knowledge Graph..."):
            # A. Smart Retrieval
            nodes, intent, retrieval_error = smart_retrieval(user_input, top_k=5)
            
            if retrieval_error:
                st.error(retrieval_error)
                st.stop()
            
            if not nodes:
                st.warning("No relevant memories found. Try rephrasing your question.")
                st.stop()
            
            # B. Store retrieval stats
            avg_boost = sum(n['boost_factor'] for n in nodes) / len(nodes) if nodes else 1.0
            st.session_state.retrieval_stats.append({
                'intent': intent['intent_type'],
                'nodes_found': len(nodes),
                'avg_boost': avg_boost
            })
            
            # C. Generate response
            response_text = generate_response(
                user_input,
                nodes,
                intent,
                st.session_state.messages[:-1]  # Exclude current user message
            )
            
            # D. Format context for storage
            context_display = format_context_for_llm(nodes, intent)
            
            # E. Display response
            st.write(response_text)
            
            # F. Show retrieval transparency
            with st.expander("Retrieval Details"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"**Intent:** {intent['intent_type']}")
                with col2:
                    st.markdown(f"**Nodes Retrieved:** {len(nodes)}")
                with col3:
                    st.markdown(f"**Avg Boost:** {avg_boost:.2f}x")
                
                st.markdown("---")
                st.markdown("**Relevance Breakdown:**")
                for idx, node in enumerate(nodes, 1):
                    st.markdown(f"**{idx}. {node['name']}**")
                    st.markdown(f"   - Score: {node['boosted_score']:.4f} (base: {node['score']:.4f} → boost: {node['boost_factor']:.2f}x)")
                    st.markdown(f"   - Reasons: {', '.join(node['boost_reasons'])}")
            
            # G. Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "retrieval_context": context_display
            })

st.markdown("---")
st.caption("Intent detection, then vector search, then boosting by priority/status/sentiment, then one hop of graph neighbours, then Gemini.")

