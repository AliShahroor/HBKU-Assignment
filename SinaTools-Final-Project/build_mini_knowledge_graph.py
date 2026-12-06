#!/usr/bin/env python3
"""Build a small reviewed graph from actual SinaTools morphology and relation output."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
data = json.loads((OUT / "all_results.json").read_text(encoding="utf-8"))

nodes = {}
edges = []


def node(node_id, label, node_type, **extra):
    nodes[node_id] = {"id": node_id, "label": label, "type": node_type, **extra}


# Add a few token-to-lemma links from the real morphology output.
for item in data["morphology"]["output"][:5]:
    token_id = "token:" + item["token"]
    lemma_id = "qabas:" + str(item["lemma_id"])
    node(token_id, item["token"], "token")
    node(lemma_id, item["lemma"], "lemma", qabas_id=item["lemma_id"], pos=item["pos"], root=item["root"])
    edges.append({"source": token_id, "relation": "has_lemma", "target": lemma_id,
                  "reviewed": True, "source_module": "SinaTools morphology"})

# Keep only the contextually supported relation from the model output.
relations = data["relation_extraction"]["output"]["relations"]
for source, relation, target, confidence in relations:
    if source == "محمود درويش" and relation == "birth_place" and target == "فلسطين":
        node("entity:mahmoud_darwish", source, "PERS")
        node("entity:palestine", target, "GPE")
        edges.append({"source": "entity:mahmoud_darwish", "relation": relation,
                      "target": "entity:palestine", "confidence": confidence,
                      "reviewed": True, "source_module": "SinaTools relation extraction"})

graph = {
    "description": "Small reviewed graph built from actual SinaTools outputs.",
    "nodes": list(nodes.values()),
    "edges": edges,
    "review_note": "Only the contextually supported birth_place prediction was retained; extra model hypotheses were rejected.",
}
(OUT / "mini_knowledge_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")

with (OUT / "knowledge_graph_nodes.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["id", "label", "type", "qabas_id", "pos", "root"])
    writer.writeheader()
    for item in graph["nodes"]:
        writer.writerow({key: item.get(key, "") for key in writer.fieldnames})

with (OUT / "knowledge_graph_edges.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["source", "relation", "target", "confidence", "reviewed", "source_module"])
    writer.writeheader()
    for item in edges:
        writer.writerow({key: item.get(key, "") for key in writer.fieldnames})

dot = ["digraph SinaToolsGraph {", "  rankdir=LR;", '  node [shape=box, style="rounded,filled"];']
for item in graph["nodes"]:
    color = "#DDEAF3" if item["type"] in {"token", "lemma"} else "#F7D9C4"
    dot.append(f'  "{item["id"]}" [label="{item["label"]}", fillcolor="{color}"];')
for edge in edges:
    dot.append(f'  "{edge["source"]}" -> "{edge["target"]}" [label="{edge["relation"]}"];')
dot.append("}")
(OUT / "mini_knowledge_graph.dot").write_text("\n".join(dot), encoding="utf-8")
print(json.dumps(graph, ensure_ascii=False, indent=2))

