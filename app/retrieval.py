# Intent detection and re-ranking for the chat app. Kept apart from the
# Streamlit code so it can be tested without Neo4j or Gemini.

CONTAINER_LABELS = {"Collection", "Area", "Domain", "Section"}

# Relationships that mean "this depends on / is part of doing that". The chat
# follows these two hops out from each hit, so "Gym day" reaches the things in
# the gym bag even though "earphones" looks nothing like the question.
DEPENDENCY_RELS = ["HAS_STEP", "HAS_SUBTASK", "REQUIRES", "REQUIRES_INGREDIENT",
                   "MENTIONS", "ADVANCES_GOAL", "TEACHES", "INSPIRES"]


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
            'content_type': ['Insight', 'Memory', 'Quote', 'Motivation', 'Concept']
        }
        intent['explanation'] = 'Detecting emotional query - finding motivational and wisdom content'
    
    return intent


def rerank(results: list, intent: dict, top_k: int = 5) -> list:
    """Re-score raw vector hits using the intent's filters and keep the top_k."""
    context_filters = intent['filters']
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
    return filtered[:top_k]


def neighbour_limit(labels: list) -> int:
    """Container nodes (collections, areas...) get more neighbours than leaf nodes."""
    return 15 if CONTAINER_LABELS.intersection(labels or []) else 5


def describe_chain(chain: dict) -> str:
    """One readable line for a two-hop dependency path."""
    line = f"{chain['start']} -{chain['rel1']}- {chain['via']} -{chain['rel2']}- {chain['end']}"
    if chain.get('end_status'):
        line += f" ({chain['end_status']})"
    return line
