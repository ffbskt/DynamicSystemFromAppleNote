from __future__ import annotations

from pathlib import Path
import sys

import networkx as nx


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Transformation import (
    count_second_level_aggregation_nodes,
    find_pattern,
    glue_patterns,
    WILDCARD,
    wildcard_matcher,
)
from utils import load_graph


G_SPACE = Path(__file__).resolve().parent / "g_space"


def run_g_space_wildcard_test() -> nx.DiGraph:
    graph = load_graph(G_SPACE)
    pattern = nx.DiGraph()
    pattern.add_node("node", type=WILDCARD, label=WILDCARD)
    pattern_list = find_pattern(graph, pattern, wildcard_matcher)
    transformed = glue_patterns(graph, pattern_list)

    matched_nodes = set().union(*(match.graph_nodes for match in pattern_list)) if pattern_list else set()
    e_nodes = [node for node, data in transformed.nodes(data=True) if data.get("type") == "E"]
    aggregation_nodes = [
        node for node, data in transformed.nodes(data=True)
        if data.get("type") == "AggregationNode"
    ]
    second_level_nodes = count_second_level_aggregation_nodes(transformed, matched_nodes)
    t_edges = [
        (source, target) for source, target, data in transformed.edges(data=True)
        if data.get("type") == "T"
    ]

    assert len(pattern_list) == graph.number_of_nodes()
    assert len(matched_nodes) == graph.number_of_nodes()
    assert len(e_nodes) == graph.number_of_nodes()
    assert len(aggregation_nodes) == 1
    assert len(second_level_nodes) == 1
    assert len(t_edges) == graph.number_of_nodes() * 2

    print(f"raw g_space: nodes={graph.number_of_nodes()} edges={graph.number_of_edges()}")
    print(f"pattern matches: {len(pattern_list)}")
    print(f"E occurrence nodes: {len(e_nodes)}")
    print(f"AggregationNodes: {len(aggregation_nodes)}")
    print(f"second-level AggregationNodes after two T edges: {len(second_level_nodes)}")
    print(f"new T abstraction edges: {len(t_edges)}")
    print(f"transformed graph: nodes={transformed.number_of_nodes()} edges={transformed.number_of_edges()}")
    return transformed


if __name__ == "__main__":
    run_g_space_wildcard_test()
