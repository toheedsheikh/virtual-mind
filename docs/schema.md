# Graph schema

Every node has one of five main labels. The ingest scripts add a second, more specific label (Goal, Book, Person, ...).

| Label | What it holds | Examples |
| --- | --- | --- |
| Action | things I do | Goal, Routine, Exercise, Task, Drill |
| Concept | things I think | Idea, Quote, Framework, Reflection, Insight |
| Resource | things I consume | Book, Recipe, Watchlist, Link |
| Entity | real-world things | Person, Brand, Ingredient |
| Event | measurements and logs | weight logs, body measurements |

Properties on every node: `id`, `name`, `type`, `description`, `origin` (Apple Notes or TickTick), `semantic_text` (the text that gets embedded) and `embedding` (768 dimensions, Gemini gemini-embedding-001).

## Hierarchy

```
Me -> Domain -> Area -> Collection -> individual nodes
```

The five domains are Health, Wealth, Wisdom, Social and Life. `graph/hierarchy_builder.py` creates them, `graph/connect_clusters.py` attaches collections to areas.

Ingestion starts out with generic edges (`CONTAINS`, `BELONGS_TO`). `graph/refine_relationships.py` asks Gemini to turn some of them into more specific ones such as `HAS_STEP` or `REQUIRES_INGREDIENT`.

TickTick checklists become `HAS_STEP` / `HAS_SUBTASK` edges. `graph/link_mentions.py` adds `MENTIONS` when a node's name contains the name of a book or other resource, e.g. "read a chapter of Lost Connections" -> Lost Connections.

## Notes

- The vector index is called `virtual_mind_index` and uses cosine similarity (`graph/rebuild_vector_index.py`).
- The schema is not enforced by the database. `graph/schema_enforcement.py` rebuilds `semantic_text` from per-prefix templates and `graph/normalize_graph.py` maps odd labels onto the five core ones.
- Nodes carry an extra `Node` label, and the vector index is defined on it.
- `graph/deduplicate_nodes.py` uses APOC, so the Neo4j container needs the APOC plugin (see `docker-compose.yml`).
- The prefixes in `ingest/ingest_apple_notes.py` (`gl_tech_`, `wo_`, `rcp_`, ...) decide which labels and default properties a note gets. Add a new prefix there if you add a new kind of note.
