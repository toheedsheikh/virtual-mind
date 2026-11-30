from retrieval import detect_intent, neighbour_limit, rerank


def hit(name, score, priority=None, status=None, medium=None, node_type=None, sentiment=None):
    return {"name": name, "score": score, "priority": priority, "status": status,
            "medium": medium, "node_type": node_type, "sentiment": sentiment,
            "labels": ["Node"], "text": name, "props": {}}


def test_intents():
    assert detect_intent("what should I eat tonight")["intent_type"] == "food"
    assert detect_intent("I'm tired")["intent_type"] == "leisure"
    assert detect_intent("what is most important right now")["intent_type"] == "priority"
    assert detect_intent("I feel down")["intent_type"] == "emotional"
    assert detect_intent("tell me about neo4j")["intent_type"] == "generic"


def test_food_wins_over_priority_when_both_match():
    # the checks run in order, so "should i eat" counts as a food question
    assert detect_intent("what should i eat")["intent_type"] == "food"


def test_priority_drops_inactive_and_ranks_high_priority_first():
    hits = [
        hit("done task", 0.9, priority=5, status="Completed"),
        hit("low task", 0.8, priority=0, status="Active"),
        hit("urgent task", 0.7, priority=5, status="Active"),
    ]
    ranked = rerank(hits, detect_intent("what should I work on"), top_k=5)
    names = [r["name"] for r in ranked]
    assert "done task" not in names
    assert names[0] == "urgent task"
    assert "high_priority" in ranked[0]["boost_reasons"]


def test_leisure_boosts_passive_content():
    hits = [hit("a task", 0.8, medium="task"), hit("a movie", 0.7, medium="Video", node_type="Movie")]
    ranked = rerank(hits, detect_intent("feeling lazy"), top_k=2)
    assert ranked[0]["name"] == "a movie"
    assert ranked[1]["boost_factor"] < 1


def test_generic_keeps_vector_order():
    hits = [hit("b", 0.5), hit("a", 0.9)]
    ranked = rerank(hits, detect_intent("anything"), top_k=1)
    assert [r["name"] for r in ranked] == ["a"]
    assert ranked[0]["boost_reasons"] == ["baseline"]


def test_containers_get_more_neighbours():
    assert neighbour_limit(["Node", "Collection"]) > neighbour_limit(["Node", "Action"])
