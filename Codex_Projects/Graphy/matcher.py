from __future__ import annotations

from typing import Any

import networkx as nx

WILDCARD = "$X"


def is_named_wildcard(value: Any) -> bool:
    value = str(value)
    return value.startswith(WILDCARD) and value != WILDCARD


def attr_match(pattern_value: Any, graph_value: Any) -> bool:
    if pattern_value == WILDCARD:
        return True
    return str(pattern_value) == str(graph_value)


def multi_wildcard_attr_match(
    pattern_value: Any,
    graph_value: Any,
    attr_scope: str,
    bindings: dict[tuple[str, str], str],
) -> bool:
    if pattern_value == WILDCARD:
        return True
    if not is_named_wildcard(pattern_value):
        return str(pattern_value) == str(graph_value)

    wildcard_name = str(pattern_value)
    graph_value = str(graph_value)
    binding_key = (attr_scope, wildcard_name)
    bound_value = bindings.get(binding_key)
    if bound_value is not None:
        return bound_value == graph_value

    if any(
        scope == attr_scope and other_name != wildcard_name and other_value == graph_value
        for (scope, other_name), other_value in bindings.items()
    ):
        return False

    bindings[binding_key] = graph_value
    return True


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


def loop_path_matcher(
    graph: nx.Graph,
    subgraph: nx.Graph,
    mapping: dict[Any, Any],
    path: list[Any] | tuple[Any, ...],
) -> bool:
    if len(subgraph.nodes) != 1:
        return False

    pattern_node = next(iter(subgraph.nodes))
    graph_node = mapping.get(pattern_node)
    if graph_node is None:
        return False

    if any(node != graph_node for node in path):
        return False

    pattern_data = subgraph.nodes[pattern_node]
    graph_data = graph.nodes[graph_node]
    for key, pattern_value in pattern_data.items():
        if not attr_match(pattern_value, graph_data.get(key)):
            return False

    self_edges = [
        data
        for source, target, data in subgraph.edges(data=True)
        if source == pattern_node and target == pattern_node
    ]
    if len(self_edges) != 1:
        return False

    graph_edge_data = graph.get_edge_data(graph_node, graph_node)
    if graph_edge_data is None:
        return False
    edge_options = graph_edge_data.values() if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)) else [graph_edge_data]
    return any(
        all(attr_match(pattern_value, edge_data.get(key)) for key, pattern_value in self_edges[0].items())
        for edge_data in edge_options
    )


def multi_wildcard_matcher(graph: nx.Graph, subgraph: nx.Graph, mapping: dict[Any, Any]) -> bool:
    bindings: dict[tuple[str, str], str] = {}

    for pattern_node, graph_node in mapping.items():
        pattern_data = subgraph.nodes[pattern_node]
        graph_data = graph.nodes[graph_node]
        for key, pattern_value in pattern_data.items():
            if not multi_wildcard_attr_match(
                pattern_value,
                graph_data.get(key),
                f"node.{key}",
                bindings,
            ):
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
            _multi_wildcard_edge_match(pattern_edge_data, edge_data, bindings)
            for edge_data in edge_options
        ):
            return False
    return True


def _multi_wildcard_edge_match(
    pattern_edge_data: dict[str, Any],
    edge_data: dict[str, Any],
    bindings: dict[tuple[str, str], str],
) -> bool:
    local_bindings = dict(bindings)
    for key, pattern_value in pattern_edge_data.items():
        if not multi_wildcard_attr_match(
            pattern_value,
            edge_data.get(key),
            f"edge.{key}",
            local_bindings,
        ):
            return False
    bindings.clear()
    bindings.update(local_bindings)
    return True
