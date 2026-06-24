from __future__ import annotations

from typing import Any

import networkx as nx

from model import Model
from searcher import PathFamilyMatch, PatternMatch


def glue_patterns(
    g_space: Model,
    matched_subg: list[PatternMatch],
    original_pattern_id: int,
) -> nx.DiGraph:
    graph = g_space.G_base
    for subgraph in matched_subg:
        aggregation_id = select_subgraph(g_space, subgraph)
        graph.add_edge(aggregation_id, original_pattern_id, type="T")
        add_match_edges(g_space, subgraph, original_pattern_id)

    g_space.G_current = graph.copy()
    return graph


def add_match_edges(
    g_space: Model,
    subgraph: PatternMatch,
    original_pattern_id: int,
) -> None:
    pattern_node_map = dict(
        zip(
            sorted(subgraph.mapping.keys(), key=str),
            sorted(g_space.NC.pattern2nodes[original_pattern_id], key=str),
        )
    )
    for pattern_node, graph_node_or_nodes in subgraph.mapping.items():
        graph_nodes = (
            graph_node_or_nodes
            if isinstance(graph_node_or_nodes, tuple)
            else (graph_node_or_nodes,)
        )
        g_space.G_base.add_edges_from(
            (graph_node, pattern_node_map[pattern_node], {"type": "M"})
            for graph_node in graph_nodes
        )


def select_subgraph(
    g_space: Model,
    subgraph: nx.DiGraph | PatternMatch,
    aggregation_node: dict[str, Any] | None = None,
) -> int:
    if isinstance(subgraph, PathFamilyMatch):
        return aggregate_existing_nodes(
            g_space,
            list(subgraph.path),
            aggregation_node,
        )
    if isinstance(subgraph, PatternMatch):
        return aggregate_existing_nodes(
            g_space,
            list(subgraph.mapping.values()),
            aggregation_node,
        )
    return copy_graph_and_aggregate(g_space, subgraph, aggregation_node)


def aggregate_existing_nodes(
    g_space: Model,
    selected_nodes: list[Any],
    aggregation_node: dict[str, Any] | None = None,
) -> int:
    graph = g_space.G_base
    if aggregation_node is None:
        aggregation_node = {"label": "$Ea", "type": "$Ea"}
    aggregation_id = g_space.NC.add_new_node(dict(aggregation_node))
    graph.add_node(aggregation_id, **g_space.NC[aggregation_id])
    graph.add_edges_from(
        (node_id, aggregation_id, {"type": "T"})
        for node_id in selected_nodes
    )
    return aggregation_id


def copy_graph_and_aggregate(
    g_space: Model,
    graph_to_copy: nx.DiGraph,
    aggregation_node: dict[str, Any] | None = None,
) -> int:
    selected_nodes = g_space.add_graph(graph_to_copy)
    return aggregate_existing_nodes(g_space, selected_nodes, aggregation_node)


def get_all_parents_by_edge(
    graph: nx.DiGraph,
    node_ids: Any | list[Any],
    edge_type: str,
) -> list[Any]:
    if isinstance(node_ids, list):
        parents = []
        for node_id in node_ids:
            parents.extend(get_all_parents_by_edge(graph, node_id, edge_type))
        return parents

    return [
        parent
        for parent in graph.predecessors(node_ids)
        if graph.edges[parent, node_ids].get("type") == edge_type
    ]


def get_subgraph_from_aggregation_id(graph: nx.DiGraph, aggregation_id: Any) -> nx.DiGraph:
    input_nodes = [
        node
        for node in graph.predecessors(aggregation_id)
        if graph.edges[node, aggregation_id].get("type") == "T"
    ]
    return graph.subgraph(input_nodes).copy()
