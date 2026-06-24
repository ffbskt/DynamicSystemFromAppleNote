from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import networkx as nx


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Transformation import find_pattern, glue_patterns, wildcard_matcher


BASE_DIR = Path(__file__).resolve().parent
VISUALIZER_PATH = PROJECT_DIR / "3d_visualizer.py"
AB_3D_HTML = BASE_DIR / "ab_base_3d.html"
AB_GLUE_LABELS_3D_HTML = BASE_DIR / "ab_glue_labels_3d.html"


def load_3d_visualizer():
    spec = importlib.util.spec_from_file_location("graph_3d_visualizer", VISUALIZER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load visualizer from {VISUALIZER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_ab_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", type="node", label="a")
    graph.add_node("b", type="node", label="b")
    graph.add_edge("a", "b", type="F")
    return graph


def glue_label(graph: nx.DiGraph, label: str) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("node", type="$X", label=label)
    matches = find_pattern(graph, pattern, wildcard_matcher)

    aggregation_node = nx.DiGraph()
    aggregation_node.add_node(f"label:{label}", type="label", label=label)
    return glue_patterns(graph, matches, aggregation_node, track_count=True)


def main() -> None:
    graph = make_ab_graph()
    visualizer = load_3d_visualizer()
    visualizer.visualize_graph_3d(graph, AB_3D_HTML, title="base graph: a --F--> b")
    glued = glue_label(graph, "a")
    glued = glue_label(glued, "b")
    visualizer.visualize_graph_3d(glued, AB_GLUE_LABELS_3D_HTML, title="glue labels a and b")

    print("base graph a-b")
    print(f"nodes: {list(graph.nodes(data=True))}")
    print(f"edges: {list(graph.edges(data=True))}")
    print(f"3d html: {AB_3D_HTML}")

    print("\nafter glue labels a and b")
    print(f"nodes count: {glued.number_of_nodes()}")
    for node, data in sorted(glued.nodes(data=True), key=lambda item: str(item[0])):
        print(f"  {node}: {data}")
    print(f"edges count: {glued.number_of_edges()}")
    for source, target, data in sorted(glued.edges(data=True), key=lambda item: (str(item[0]), str(item[1]))):
        print(f"  {source} -> {target}: {data}")
    print(f"3d html: {AB_GLUE_LABELS_3D_HTML}")


if __name__ == "__main__":
    main()
