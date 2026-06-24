from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from paths import expand_path, expand_path_dfs
from vis import visualize_glued_graph


def build_loop_family_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ea_actions", label="actions 0-3 fully connected", type="$Ea", stype="$Ea_family")
    actions = []
    for index in range(4):
        node = f"a{index + 1}"
        actions.append(node)
        graph.add_node(node, label=node, type="act", action=index)
        graph.add_edge("Ea_actions", node, type="T")

    graph.add_node("src", label="src", type="src")
    graph.add_node("trg", label="trg", type="trg")
    graph.add_edge("src", "a1", type="N")
    graph.add_edge("trg", "a3", type="N")
    graph.add_edge("trg", "a4", type="N")
    graph.add_node("count_lt3", label="<3", type="count")

    for source_index, source in enumerate(actions):
        for target_index, target in enumerate(actions):
            edge_node = f"En_{source}_{target}"
            weight = float((source_index + 1) + (target_index + 1))
            graph.add_node(edge_node, label="En", type="En", weight=weight)
            graph.add_edge("Ea_actions", edge_node, type="T")
            graph.add_edge(source, edge_node, type="N", weight=weight)
            graph.add_edge(edge_node, target, type="N")
            graph.add_edge(edge_node, "count_lt3", type="N")
    return graph


def path_text(graph: nx.DiGraph, path: list[str]) -> str:
    return "->".join(str(graph.nodes[node]["label"]) for node in path)


def main() -> None:
    graph = build_loop_family_graph()
    out_path = PROJECT_DIR / "paths" / "png" / "simple_loop_family_actions.png"
    visualize_glued_graph(graph, out_path, title="Ea family: actions 0-3 fully connected through En", figsize=(20, 14))
    print(f"png: {out_path}")

    print("random expand_path:")
    for index, item in enumerate(expand_path(graph, runs=10, max_length=10, seed=7), start=1):
        print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")

    print("dfs expand_path_dfs:")
    for index, item in enumerate(expand_path_dfs(graph, max_length=10), start=1):
        print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")


if __name__ == "__main__":
    main()
