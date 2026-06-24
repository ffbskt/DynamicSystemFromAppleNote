from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from paths import down_path, expand_path, expand_path_dfs
from vis import visualize_glued_graph


OUT_DIR = PROJECT_DIR / "paths" / "png"


def build_explicit_composition_graph() -> nx.DiGraph:
    graph = _base_two_family_graph()
    _add_action_bridge(graph, "a2", "a3", "En_bridge_a2_a3", count_node="count_2")
    return graph


def build_middle_composition_graph() -> nx.DiGraph:
    graph = _base_two_family_graph()
    graph.add_node("En_Ea12_Ea34", label="En", type="En", weight=2.0)
    graph.add_node("count_2", label="2", type="count")
    graph.add_edge("Ea_left", "En_Ea12_Ea34", type="N", weight=2.0)
    graph.add_edge("En_Ea12_Ea34", "Ea_right", type="N")
    graph.add_edge("En_Ea12_Ea34", "count_2", type="N")
    graph.add_edge("Ea_top", "En_Ea12_Ea34", type="T")
    return graph


def path_text(graph: nx.DiGraph, path: Iterable[str]) -> str:
    return "->".join(str(graph.nodes[node]["label"]) for node in path)


def print_outputs(name: str, graph: nx.DiGraph, *, dfs_length: int = 7) -> None:
    print(f"{name} random expand_path:")
    for index, item in enumerate(expand_path(graph, runs=10, max_length=10, seed=4), start=1):
        print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")

    paths = expand_path_dfs(graph, max_length=dfs_length)
    print(f"{name} dfs expand_path_dfs length<{dfs_length + 1}: {len(paths)} paths")
    for index, item in enumerate(paths, start=1):
        print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    explicit = build_explicit_composition_graph()
    middle = build_middle_composition_graph()
    lowered = down_path(middle)

    explicit_png = OUT_DIR / "composition_explicit_a2_a3_bridge.png"
    middle_png = OUT_DIR / "composition_middle_before_down_path.png"
    lowered_png = OUT_DIR / "composition_after_down_path.png"

    visualize_glued_graph(explicit, explicit_png, title="composition: explicit a2 -> En -> a3", figsize=(18, 12))
    visualize_glued_graph(middle, middle_png, title="composition: Ea -> En -> Ea before down_path", figsize=(18, 12))
    visualize_glued_graph(lowered, lowered_png, title="composition: after down_path", figsize=(18, 12))
    print(f"png explicit: {explicit_png}")
    print(f"png before:   {middle_png}")
    print(f"png after:    {lowered_png}")

    print_outputs("explicit", explicit)
    print_outputs("after down_path", lowered)


def _base_two_family_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Ea_top", label="composition Ea", type="$Ea", stype="$Ea_composition")
    graph.add_node("Ea_left", label="full path a1-a2", type="$Ea", stype="$Ea_family")
    graph.add_node("Ea_right", label="full path a3-a4", type="$Ea", stype="$Ea_family")
    graph.add_edge("Ea_top", "Ea_left", type="T")
    graph.add_edge("Ea_top", "Ea_right", type="T")

    for action in ["a1", "a2", "a3", "a4"]:
        graph.add_node(action, label=action, type="act")
    for action in ["a1", "a2"]:
        graph.add_edge("Ea_left", action, type="T")
    for action in ["a3", "a4"]:
        graph.add_edge("Ea_right", action, type="T")

    graph.add_node("src", label="src", type="src")
    graph.add_node("trg", label="trg", type="trg")
    graph.add_edge("src", "a1", type="N")
    graph.add_edge("trg", "a4", type="N")
    graph.add_node("count_lt3", label="<3", type="count")

    _add_full_connections(graph, "Ea_left", ["a1", "a2"], "count_lt3")
    _add_full_connections(graph, "Ea_right", ["a3", "a4"], "count_lt3")
    return graph


def _add_full_connections(graph: nx.DiGraph, ea_node: str, actions: list[str], count_node: str) -> None:
    for source in actions:
        for target in actions:
            edge_node = f"En_{source}_{target}"
            graph.add_node(edge_node, label="En", type="En", weight=1.0)
            graph.add_edge(ea_node, edge_node, type="T")
            graph.add_edge(source, edge_node, type="N", weight=1.0)
            graph.add_edge(edge_node, target, type="N")
            graph.add_edge(edge_node, count_node, type="N")


def _add_action_bridge(graph: nx.DiGraph, source: str, target: str, edge_node: str, *, count_node: str) -> None:
    if count_node not in graph:
        graph.add_node(count_node, label="2", type="count")
    graph.add_node(edge_node, label="En", type="En", weight=2.0)
    graph.add_edge("Ea_top", edge_node, type="T")
    graph.add_edge(source, edge_node, type="N", weight=2.0)
    graph.add_edge(edge_node, target, type="N")
    graph.add_edge(edge_node, count_node, type="N")


if __name__ == "__main__":
    main()
