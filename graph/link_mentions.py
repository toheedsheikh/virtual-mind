# Links any node whose text mentions a book, show, app, person or brand by name,
# e.g. "read a chapter of Lost Connections" -[:MENTIONS]-> (Lost Connections).
# Plain string matching, so it only catches exact names, but it is cheap and
# it connects tasks to the resources they are about, which vector similarity
# alone often misses.

import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

load_dotenv()

graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

TARGET_LABELS = ["Resource", "Entity"]
MIN_NAME_LENGTH = 5  # skip short names like "Oats" that match everywhere

LINK_QUERY = """
MATCH (target:Node)
WHERE any(l IN labels(target) WHERE l IN $labels)
  AND NOT target:Collection
  AND size(target.name) >= $min_len
WITH target
MATCH (n:Node)
WHERE n <> target
  AND NOT n:Collection
  AND toLower(coalesce(n.name, '')) CONTAINS toLower(target.name)
  AND toLower(n.name) <> toLower(target.name)
MERGE (n)-[r:MENTIONS]->(target)
RETURN n.name AS source, target.name AS target
"""

if __name__ == "__main__":
    links = graph.query(LINK_QUERY, params={"labels": TARGET_LABELS, "min_len": MIN_NAME_LENGTH})
    for link in links:
        print(f"   {link['source']} --[MENTIONS]--> {link['target']}")
    print(f"Done, {len(links)} MENTIONS links.")
