# Draws one domain of the graph (domain -> areas -> collections -> items) to a PNG.
# This is how docs/graph.png was made from the sample data.
#   python tools/draw_graph.py --domain HEALTH --out docs/graph.png
# Needs networkx and matplotlib (pip install networkx matplotlib scipy).

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from dotenv import load_dotenv
from neo4j import GraphDatabase

QUERY = """
MATCH (d:Domain {name: $domain})<-[:PART_OF_DOMAIN]-(a:Area)<-[:BELONGS_TO]-(c:Collection)-[:CONTAINS]->(x)
RETURN d.name AS d, a.name AS a, c.name AS c, x.name AS x
"""

STYLE = {  # colour, node size, font size
    "domain": ("#d1495b", 2600, 13),
    "area": ("#edae49", 1500, 11),
    "collection": ("#00798c", 1000, 10),
    "item": ("#a3c4bc", 450, 9),
}


def short(name, n=32):
    name = name or ""
    return name if len(name) <= n else name[:n].rsplit(" ", 1)[0] + "..."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="HEALTH")
    p.add_argument("--out", default="docs/graph.png")
    args = p.parse_args()

    load_dotenv()
    driver = GraphDatabase.driver(os.getenv("NEO4J_URI"),
                                  auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
    G, kind = nx.Graph(), {}
    with driver.session() as s:
        for r in s.run(QUERY, domain=args.domain):
            for name, k in ((r["d"], "domain"), (r["a"], "area"), (r["c"], "collection"), (r["x"], "item")):
                kind.setdefault(name, k)
            G.add_edge(r["d"], r["a"])
            G.add_edge(r["a"], r["c"])
            G.add_edge(r["c"], r["x"])
    driver.close()
    if not G:
        raise SystemExit(f"nothing found under domain {args.domain}")

    pos = nx.kamada_kawai_layout(G)
    plt.figure(figsize=(15, 10))
    nx.draw_networkx_edges(G, pos, edge_color="#bbbbbb", width=1.2)
    for k, (colour, size, font) in STYLE.items():
        nodes = [n for n in G if kind[n] == k]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=colour, node_size=size,
                               edgecolors="white", linewidths=1.5)
        nx.draw_networkx_labels(G, {n: pos[n] for n in nodes}, labels={n: short(n) for n in nodes},
                                font_size=font, font_weight="normal" if k == "item" else "bold")
    handles = [plt.Line2D([], [], marker="o", ls="", color=v[0], markersize=12, label=k.title())
               for k, v in STYLE.items()]
    plt.legend(handles=handles, loc="lower left", frameon=False, fontsize=12)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=160, facecolor="white")
    print(f"saved {args.out} ({G.number_of_nodes()} nodes)")


if __name__ == "__main__":
    main()
