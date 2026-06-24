from __future__ import annotations

from typing import Any

import networkx as nx

from Agents.A2.Transformation.utils import WILDCARD


def attr_match(pattern_value: Any, graph_value: Any) -> bool:
    if pattern_value == WILDCARD:
        return True
    return str(pattern_value) == str(graph_value)


def wildcard_matcher(graph: nx.Graph, subgraph: nx.Graph, mapping: dict[Any, Any]) -> bool:
    for pattern_node, graph_node in mapping.items():
        pattern_data = subgraph.nodes[pattern_node]
        graph_data = graph.nodes[graph_node]
        for key, pattern_value in pattern_data.items():
            if not attr_match(pattern_value, graph_data.get(key)):
                return False

    for pattern_source, pattern_target, pattern_edge_data in subgraph.edges(data=True):
        graph_source = mapping[pattern_source]
        graph_target = mapping[pattern_target]
        graph_edge_data = graph.get_edge_data(graph_source, graph_target)
        if graph_edge_data is None:
            return False
        if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
            edge_options = graph_edge_data.values()
        else:
            edge_options = [graph_edge_data]
        if not any(
            all(attr_match(pattern_value, edge_data.get(key)) for key, pattern_value in pattern_edge_data.items())
            for edge_data in edge_options
        ):
            return False
    return True
