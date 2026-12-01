# Virtual Mind

A "second brain" I built for myself. My notes and TickTick tasks go into a Neo4j graph, every node also gets a Gemini embedding, and a Streamlit chat answers questions by combining vector search with a walk through the graph around the hits.

Plain vector search over personal notes tends to mix up kinds of things, so before searching, the retrieval here guesses what kind of question it is (food, low energy, priorities, how I feel) and boosts matching node types, priority and status. The graph then adds the neighbours of the top hits as context.

![chat](docs/chat.png)

*Asking "What should I work on today?" against the sample data. The panel at the bottom shows the detected intent and why each memory was ranked where it is.*

## Why a graph and not just vector search

Vector search finds notes that *sound like* the question. A lot of what I actually need is connected to the question without sounding like it. "Earphones" has nothing in common with "I am thinking of going to the gym", but it is in my gym bag, and packing the gym bag is a step of my gym day. That chain only exists as relationships, so I keep the notes in a graph:

- **Relationships are explicit.** A task HAS_STEP its steps, a step HAS_SUBTASK its items, a plan step MENTIONS the book it refers to. The model does not have to guess how two notes relate.
- **Dependencies can be followed several hops.** The chat follows a small set of dependency relationships (`DEPENDENCY_RELS` in `app/retrieval.py`) two hops out from each hit, so a hit on "Gym day" brings in what the gym day depends on.
- **Context that is not similar still comes in.** A book I am reading, the steps of a plan, the items in a bag. None of them would rank in the top 5 for the question.
- **Answers can be traced.** The Retrieval Details panel shows the exact paths that were followed, so I can see why something was in the answer.
- **Structure for questions about my own stuff.** "Which books am I reading" or "what is in this collection" are walks over the graph rather than similarity guesses.

The sidebar has a **Use graph context** switch to compare the two. Same question, same five vector hits, against the sample data:

![gym](docs/gym_graph_off_vs_on.png)

With the graph off, the answer knows there is a gym day and a gym bag task and mentions gym shoes, because those were in the top 5. With the graph on, it also gets the protein shake 30 minutes before, the 10 minute warm up, and the earphones, water bottle and towel in the bag, all two hops away.

The second example is a feelings question. The emotional intent boosts quotes I wrote and my own motivations, so those come up either way. The graph adds my "When I feel low" plan and, through the plan step that mentions it, the book I am currently reading:

![feeling low](docs/feeling_low.png)

The graph is not magic here. The sample data was written so that these links exist (the gym bag items are subtasks in TickTick, and `graph/link_mentions.py` links a step to a book whose title it contains). On my own notes the links are only as good as what ingestion and the cleanup passes produce.

```mermaid
flowchart LR
    A[Apple Notes JSON] --> I[ingest scripts]
    T[TickTick export] --> I
    I -->|nodes + Gemini embeddings| N[(Neo4j)]
    G[graph/ cleanup scripts] --> N
    Q[question] --> D[intent detection]
    D --> V[vector search]
    N --> V
    V --> R[re-rank by priority, status, type]
    R --> X[add graph neighbours and two-hop paths]
    N --> X
    X --> L[Gemini answer]
```

## What is in here

```
ingest/    load data into Neo4j (Apple Notes JSON, TickTick export)
graph/     scripts that reshape the graph after ingestion
app/       the chat app
tools/     a retrieval debugger and a "what did not get ingested" checker
tests/     tests for the intent detection and re-ranking
data/sample/   made-up notes and tasks in the same format as my real ones
docs/schema.md how the graph is laid out
```

My real notes and tasks are not in this repo. The sample data is invented so the pipeline can run end to end.

## Running it

You need Python 3.10+, Docker and a Gemini API key.

```bash
git clone <this repo>
cd virtual-mind
python -m venv venv && source venv/bin/activate     # venv\Scripts\activate on Windows
pip install -r requirements.txt

cp .env.example .env     # fill in GOOGLE_API_KEY and NEO4J_PASSWORD
docker compose up -d     # Neo4j on localhost:7687 (password in docker-compose.yml, change it)
```

Run the scripts from the repo root, in this order:

```bash
python ingest/ingest_apple_notes.py      # wipes the database first, then loads data/sample/apple_notes.json
python ingest/ingest_ticktick.py         # loads data/sample/ticktick.json using Gemini
python graph/hierarchy_builder.py
python graph/connect_clusters.py
python graph/rebuild_vector_index.py
python graph/deduplicate_nodes.py        # optional: merge near-duplicate nodes
python graph/schema_enforcement.py       # optional
python graph/rewire.py                   # optional: Gemini proposes extra links, needs GOOGLE_API_KEYS
python graph/link_mentions.py            # link steps to the books/things they name
python graph/rebuild_vector_index.py
streamlit run app/chat.py
```

`ingest_apple_notes.py` runs `MATCH (n) DETACH DELETE n` before it loads anything, so do not point it at a database you care about.

On the sample data the whole sequence takes about two minutes with a free Gemini key. The bulk work (classifying tasks, rewiring) uses `gemini-3.5-flash-lite` and the chat answers use `gemini-2.5-flash`. Both can be changed with `GEMINI_MODEL` and `GEMINI_CHAT_MODEL` in `.env`.

To use your own data, put exports in `data/private/` (it is gitignored). The scripts pick that up over the sample files. `ingest/extract_ticktick.py` pulls tasks from TickTick for you, but it needs a TickTick app registered and your account password in `.env`.

The rest of `graph/` (`refine_relationships.py`, `normalize_graph.py`) are cleanup passes I wrote while the graph was changing shape. They are not needed for a fresh run, and they assume the graph I had at the time. The screenshots in this README come from the sequence above on the sample data.

The graph for one domain of the sample data looks like this (`tools/draw_graph.py`):

![graph](docs/graph.png)

## How retrieval works

`app/chat.py` does roughly this for every question:

1. Look for keywords to decide the intent: food, leisure, priority, emotional, or generic.
2. Pull more vector hits than needed from `virtual_mind_index` (even more for "what should I do" questions, since those drop everything that is not active).
3. Re-score them: bump priority and status for "what should I do" questions, bump low-energy content when I say I am tired, bump quotes and reflections for emotional questions.
4. Take the top 5 and add their direct neighbours from the graph (up to 15 for container nodes like collections and areas, 5 for the rest), plus two-hop paths along dependency relationships (steps, subtasks, requirements, mentions). The sidebar switch turns this step off.
5. Send that context to Gemini 2.5 Flash. The prompt tells it to answer from the retrieved details and to say "This isn't in my memory yet" when the graph has nothing on it.

`tools/retrieval_debugger.py` shows the basic and the boosted ranking side by side (`streamlit run tools/retrieval_debugger.py`). The intent detection and re-ranking live in `app/retrieval.py` and have tests (`pytest`).

The retrieval debugger puts plain vector search next to the boosted ranking. For a food question the boosted side pulls up the ingredients and the Paneer bhurji recipe and drops "Buy groceries":

![debugger](docs/retrieval_debugger.png)

## Limitations

- The two-hop expansion follows a fixed list of relationship types and returns at most 12 paths per hit. On a dense graph it can pull in noise.
- The intent detection is a handful of keyword lists. A question phrased in a way I did not think of falls back to plain vector search.
- The boost multipliers are fixed numbers in the code, picked for my own data. They may not suit yours.
- Ingestion makes a lot of Gemini calls. On the free tier you will hit rate limits (`gemini-2.5-flash` allows only about 20 requests a day per key at the moment), which is why the TickTick ingest waits and retries and `graph/rewire.py` rotates keys and saves its progress.
- Only Neo4j 5 and Gemini embeddings (`gemini-embedding-001` cut down to 768 dimensions) are supported. Changing the embedding model means rebuilding the index.
- Only the intent detection and re-ranking have tests. The ingest and graph scripts are checked by running them against a local Neo4j.
- Some scripts print a lot and have little error handling.

## Stack

Python, Neo4j, LangChain, Google Gemini (embeddings and chat), Streamlit, Docker.

LangChain is only a thin layer here: the Neo4j wrapper, the Gemini chat and embedding classes, and prompt templates with JSON output parsing. The retrieval itself is plain Cypher and Python.
