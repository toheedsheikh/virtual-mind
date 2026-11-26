# Virtual Mind

A "second brain" I built for myself. My notes and TickTick tasks go into a Neo4j graph, every node also gets a Gemini embedding, and a Streamlit chat answers questions by combining vector search with a walk through the graph around the hits.

Plain vector search over personal notes tends to mix up kinds of things, so before searching, the retrieval here guesses what kind of question it is (food, low energy, priorities, how I feel) and boosts matching node types, priority and status. The graph then adds the neighbours of the top hits as context.

## What is in here

```
ingest/    load data into Neo4j (Apple Notes JSON, TickTick export)
graph/     scripts that reshape the graph after ingestion
app/       the chat app
tools/     a retrieval debugger and a "what did not get ingested" checker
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
streamlit run app/chat.py
```

`ingest_apple_notes.py` runs `MATCH (n) DETACH DELETE n` before it loads anything, so do not point it at a database you care about.

To use your own data, put exports in `data/private/` (it is gitignored). The scripts pick that up over the sample files. `ingest/extract_ticktick.py` pulls tasks from TickTick for you, but it needs a TickTick app registered and your account password in `.env`.

The other scripts in `graph/` (`refine_relationships.py`, `rewire.py`, `normalize_graph.py`, `deduplicate_nodes.py`, `schema_enforcement.py`) are cleanup passes I wrote while the graph was changing shape. They are not all needed for a fresh run, and a few of them assume the graph I had at the time.

## How retrieval works

`app/chat.py` does roughly this for every question:

1. Look for keywords to decide the intent: food, leisure, priority, emotional, or generic.
2. Pull more vector hits than needed from the `vector_index`.
3. Re-score them: bump priority and status for "what should I do" questions, bump low-energy content when I say I am tired, bump quotes and reflections for emotional questions.
4. Take the top 5 and add their direct neighbours from the graph (more for container nodes like collections and areas).
5. Send that context to Gemini 2.5 Flash. The prompt tells it to answer from the retrieved details and to say "This isn't in my memory yet" when the graph has nothing on it.

`tools/retrieval_debugger.py` shows the basic and the boosted ranking side by side.

## Limitations

- The intent detection is a handful of keyword lists. A question phrased in a way I did not think of falls back to plain vector search.
- The boost multipliers are fixed numbers in the code, picked for my own data. They may not suit yours.
- Ingestion makes a lot of Gemini calls. On the free tier you will hit rate limits, which is why `graph/rewire.py` rotates keys and saves its progress.
- Only Neo4j 5 and Gemini embeddings (`text-embedding-004`, 768 dimensions) are supported. Changing the embedding model means rebuilding the index.
- There are no automated tests. The debugger page is the only way I check retrieval.
- Some scripts print a lot and have little error handling.

## Stack

Python, Neo4j, LangChain, Google Gemini (embeddings and chat), Streamlit, Docker.
