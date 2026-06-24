from __future__ import annotations

from typing import Any

import networkx as nx

from .aggregation import aggregate_existing_nodes, get_all_parents_by_edge, get_subgraph_from_aggregation_id
from .matcher import WILDCARD
from .model import Model


def add_transform(
    g_space: Model,
    transform_graph: nx.DiGraph,
    base_pattern_id: int,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]] | None = None,
) -> int:
    transform_node_map = g_space.add_graph(transform_graph)
    transform_aggregation_id = aggregate_existing_nodes(
        g_space,
        transform_node_map,
        aggregation_node={"label": "$Etr", "type": "$Etr"},
    )
    g_space.G_base.add_edge(base_pattern_id, transform_aggregation_id, type="Tr")

    if pattern_to_transform:
        items = pattern_to_transform.items() if isinstance(pattern_to_transform, dict) else pattern_to_transform
        for pattern_key, transform_key in items:
            g_space.G_base.add_edge(
                _resolve_node_key(pattern_key, g_space.NC.pattern2nodes[base_pattern_id]),
                _resolve_node_key(transform_key, transform_node_map, list(transform_graph.nodes)),
                type="Tr",
            )

    g_space.G_current = g_space.G_base.copy()
    return transform_aggregation_id


def apply_transformation(
    g_space: Model,
    transform_aggregation_id: int,
    base_pattern_id: int,
) -> nx.DiGraph:
    input_aggregation_ids = get_all_parents_by_edge(g_space.G_base, base_pattern_id, edge_type="T")
    transform_nodes = [
        node
        for node in g_space.G_base.predecessors(transform_aggregation_id)
        if g_space.G_base.edges[node, transform_aggregation_id].get("type") == "T"
    ]

    for input_aggregation_id in input_aggregation_ids:
        output_nodes = materialize_transform_output(g_space, input_aggregation_id, transform_nodes)
        output_aggregation_id = aggregate_existing_nodes(g_space, output_nodes)
        g_space.G_base.add_edge(transform_aggregation_id, output_aggregation_id, type="O")
        g_space.G_base.add_edge(input_aggregation_id, output_aggregation_id, type="Tr")

    g_space.G_current = g_space.G_base.copy()
    return g_space.G_base


def materialize_transform_output(
    g_space: Model,
    input_aggregation_id: int,
    transform_nodes: list[int],
) -> list[int]:
    graph = g_space.G_base
    matched_nodes_by_transform = {
        transform_node: matched_nodes_for_transform(g_space, input_aggregation_id, transform_node)
        for transform_node in transform_nodes
    }

    output_nodes = []
    transform_to_copy = {}
    for transform_node in transform_nodes:
        data = transform_output_data(
            graph.nodes[transform_node],
            [graph.nodes[node] for node in matched_nodes_by_transform[transform_node]],
        )
        copy_id = g_space.NC.add_new_node(data)
        graph.add_node(copy_id, **g_space.NC[copy_id])
        graph.add_edge(transform_node, copy_id, type="M")
        output_nodes.append(copy_id)
        transform_to_copy[transform_node] = copy_id

    for source, target, data in graph.subgraph(transform_nodes).edges(data=True):
        graph.add_edge(transform_to_copy[source], transform_to_copy[target], **dict(data))

    matched_to_outputs: dict[Any, list[Any]] = {}
    for transform_node, matched_nodes in matched_nodes_by_transform.items():
        for matched_node in matched_nodes:
            matched_to_outputs.setdefault(matched_node, []).append(transform_to_copy[transform_node])

    for matched_node, output_nodes_for_match in matched_to_outputs.items():
        for source, _, data in list(graph.in_edges(matched_node, data=True)):
            if data.get("type") in {"T", "Tr", "O", "F", "M"}:
                continue
            if source not in matched_to_outputs:
                for output_node in output_nodes_for_match:
                    graph.add_edge(source, output_node, **dict(data))

        for _, target, data in list(graph.out_edges(matched_node, data=True)):
            if data.get("type") in {"T", "Tr", "O", "F", "M"}:
                continue
            if target not in matched_to_outputs:
                for output_node in output_nodes_for_match:
                    graph.add_edge(output_node, target, **dict(data))

    return output_nodes


def matched_nodes_for_transform(
    g_space: Model,
    input_aggregation_id: int,
    transform_node: int,
) -> list[Any]:
    input_nodes = set(get_subgraph_from_aggregation_id(g_space.G_base, input_aggregation_id).nodes)
    matched_nodes = []
    for pattern_node in pattern_nodes_linked_to_transform(g_space, transform_node):
        for source in g_space.G_base.predecessors(pattern_node):
            if source in input_nodes and g_space.G_base.edges[source, pattern_node].get("type") == "M":
                matched_nodes.append(source)
    return matched_nodes


def transform_output_data(
    transform_data: dict[str, Any],
    matched_data_items: list[dict[str, Any]],
) -> dict[str, Any]:
    data = dict(transform_data)
    for matched_data in matched_data_items:
        for key, value in transform_data.items():
            if str(value).startswith(WILDCARD):
                data[key] = matched_data.get(key)
    return data


def pattern_nodes_linked_to_transform(g_space: Model, transform_node: int) -> list[int]:
    return [
        pattern_node
        for pattern_node in g_space.G_base.predecessors(transform_node)
        if g_space.G_base.edges[pattern_node, transform_node].get("type") == "Tr"
    ]


def _resolve_node_key(key: Any, copied_nodes: list[int], original_nodes: list[Any] | None = None) -> int:
    if isinstance(key, int):
        return copied_nodes[key]
    if original_nodes is not None and key in original_nodes:
        return copied_nodes[original_nodes.index(key)]
    if key in copied_nodes:
        return key
    raise KeyError(f"Cannot resolve node key {key!r}")
