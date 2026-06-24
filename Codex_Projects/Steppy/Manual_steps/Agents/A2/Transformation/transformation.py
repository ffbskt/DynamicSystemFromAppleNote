from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Iterable

import networkx as nx


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Transformation.matcher import wildcard_matcher
from Agents.A2.Transformation.searcher import find_pattern
from Agents.A2.Transformation.utils import (
    PatternMatch,
    WILDCARD,
    edge_attr_options,
    merged_edge_attrs,
    next_named_node,
)


def _copy_node_attrs(graph: nx.DiGraph, node: Any) -> dict[str, Any]:
    attrs = dict(graph.nodes[node])
    attrs["origin"] = node
    return attrs


def g2eng(graph: nx.DiGraph, nodes: Iterable[Any] | str = "All") -> nx.DiGraph:
    transformed = graph.copy()
    func_node = "func:g2eng"
    if func_node not in transformed:
        transformed.add_node(func_node, type="func", label="g2eng")

    if nodes == "All":
        selected_nodes = None
    else:
        selected_nodes = set(nodes)

    original_edges = [
        (source, target, dict(data))
        for source, target, data in graph.edges(data=True)
        if selected_nodes is None or source in selected_nodes or target in selected_nodes
    ]

    for source, target, data in original_edges:
        transform_node = next_named_node(transformed, "$T:g2eng:")
        occurrence_node = next_named_node(transformed, "$E:g2eng:")
        source_copy = next_named_node(transformed, f"{source}':")
        target_copy = next_named_node(transformed, f"{target}':")
        ne_node = next_named_node(transformed, "NE:")
        edge_type = data.get("type")

        transformed.add_node(
            transform_node,
            type="$T",
            label="g2eng",
            func=func_node,
            source=source,
            target=target,
        )
        transformed.add_node(
            occurrence_node,
            type="$E",
            label="g2eng",
            func=func_node,
            transform=transform_node,
            source=source,
            target=target,
        )
        transformed.add_node(source_copy, **_copy_node_attrs(graph, source))
        transformed.add_node(target_copy, **_copy_node_attrs(graph, target))
        transformed.add_node(
            ne_node,
            type="NE",
            label="NE",
            original_source=source,
            original_target=target,
            original_edge_type=edge_type,
        )

        transformed.add_edge(source, transform_node, type="Tr")
        transformed.add_edge(target, transform_node, type="Tr")
        transformed.add_edge(transform_node, occurrence_node, type="T")
        transformed.add_edge(occurrence_node, func_node, type="T")
        transformed.add_edge(transform_node, source_copy, type="Tr", role="source_copy")
        transformed.add_edge(transform_node, target_copy, type="Tr", role="target_copy")
        transformed.add_edge(source, source_copy, type="Tr", role="copy")
        transformed.add_edge(target, target_copy, type="Tr", role="copy")
        transformed.add_edge(source_copy, ne_node, **data)
        transformed.add_edge(ne_node, target_copy, **data)
    return transformed


def del_subg(graph: nx.DiGraph, pattern_list: list[PatternMatch]) -> nx.DiGraph:
    transformed = graph.copy()

    for match in pattern_list:
        subgraph_nodes = match.graph_nodes
        if not subgraph_nodes.issubset(transformed.nodes):
            continue

        incoming = []
        outgoing = []
        for node in subgraph_nodes:
            for predecessor in transformed.predecessors(node):
                if predecessor not in subgraph_nodes:
                    incoming.append((predecessor, node))
            for successor in transformed.successors(node):
                if successor not in subgraph_nodes:
                    outgoing.append((node, successor))

        for predecessor, in_node in incoming:
            incoming_attrs = edge_attr_options(transformed, predecessor, in_node)
            for out_node, successor in outgoing:
                if predecessor == successor:
                    continue
                outgoing_attrs = edge_attr_options(transformed, out_node, successor)
                attrs = merged_edge_attrs(incoming_attrs, outgoing_attrs)
                transformed.add_edge(predecessor, successor, **attrs)

        transformed.remove_nodes_from(subgraph_nodes)

    return transformed


def glue_patterns(
    graph: nx.DiGraph,
    pattern_list: list[PatternMatch],
    aggregation_node: nx.DiGraph | dict[str, Any] | str | None = None,
    *,
    track_count: bool = True,
) -> nx.DiGraph:
    transformed = graph.copy()
    if aggregation_node is None:
        aggregation_id = "Aggregation"
        aggregation_attrs = {"type": "AggregationNode", "label": "Aggregation"}
    elif isinstance(aggregation_node, nx.Graph):
        aggregation_nodes = list(aggregation_node.nodes(data=True))
        if len(aggregation_nodes) != 1:
            raise ValueError("aggregation_node graph must contain exactly one node")
        aggregation_id, aggregation_attrs = aggregation_nodes[0]
        aggregation_attrs = dict(aggregation_attrs)
    elif isinstance(aggregation_node, str):
        aggregation_id = aggregation_node
        aggregation_attrs = {"type": "AggregationNode", "label": aggregation_node}
    else:
        aggregation_attrs = dict(aggregation_node)
        aggregation_id = str(aggregation_attrs.pop("id", f"Aggregation:{aggregation_attrs}"))

    if aggregation_id not in transformed:
        if track_count:
            aggregation_attrs["count"] = 0
        transformed.add_node(aggregation_id, **aggregation_attrs)
    else:
        transformed.nodes[aggregation_id].update(aggregation_attrs)
        if track_count and "count" not in transformed.nodes[aggregation_id]:
            transformed.nodes[aggregation_id]["count"] = 0

    if track_count:
        transformed.nodes[aggregation_id]["count"] += len(pattern_list)

    for index, match in enumerate(pattern_list):
        e_node = next_named_node(transformed, f"E:{aggregation_id}:")
        transformed.add_node(
            e_node,
            type="E",
            label=aggregation_attrs.get("label"),
            aggregation=aggregation_id,
            match_index=index,
            source_nodes=sorted(match.graph_nodes, key=str),
        )

        for graph_node in sorted(match.graph_nodes, key=str):
            transformed.add_edge(graph_node, e_node, type="T")
        transformed.add_edge(e_node, aggregation_id, type="T")

    return transformed


def _remove_occurrence_nodes(
    graph: nx.DiGraph,
    aggregation_id: str,
) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("e", type="E", label=WILDCARD, aggregation=aggregation_id)
    pattern_list = find_pattern(graph, pattern, wildcard_matcher)
    return del_subg(graph, pattern_list)


def lift_type_and_label_with_patterns(graph: nx.DiGraph) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("node", type=WILDCARD, label=WILDCARD)
    pattern_list = find_pattern(graph, pattern, wildcard_matcher)

    with_type = graph
    for node_type in sorted({str(data.get("type")) for _, data in graph.nodes(data=True)}):
        type_matches = [
            match for match in pattern_list
            if str(graph.nodes[next(iter(match.graph_nodes))].get("type")) == node_type
        ]
        aggregation_id = f"type:{node_type}"
        with_type_occurrences = glue_patterns(
            with_type,
            type_matches,
            {"id": aggregation_id, "type": "type", "label": node_type},
        )
        with_type = _remove_occurrence_nodes(with_type_occurrences, aggregation_id)

    lifted = with_type
    for label in sorted({str(data.get("label")) for _, data in graph.nodes(data=True)}):
        label_matches = [
            match for match in pattern_list
            if str(graph.nodes[next(iter(match.graph_nodes))].get("label")) == label
        ]
        aggregation_id = f"label:{label}"
        with_label_occurrences = glue_patterns(
            lifted,
            label_matches,
            {"id": aggregation_id, "type": "label", "label": label},
        )
        lifted = _remove_occurrence_nodes(with_label_occurrences, aggregation_id)

    seen_pairs = {
        (str(data.get("type")), str(data.get("label")))
        for _, data in graph.nodes(data=True)
    }
    for node_type, label in seen_pairs:
        type_node = f"type:{node_type}"
        label_node = f"label:{label}"
        if type_node in lifted and label_node in lifted and not lifted.has_edge(type_node, label_node):
            lifted.add_edge(type_node, label_node, type="T", role="type-label")
    for source, target, data in lifted.edges(data=True):
        if data.get("type") != "T" or data.get("role") is not None:
            continue
        target_type = lifted.nodes[target].get("type")
        if target_type == "type":
            data["role"] = "type"
        elif target_type == "label":
            data["role"] = "label"
    for _, data in lifted.nodes(data=True):
        if data.get("type") in {"type", "label"}:
            data.pop("count", None)
    return lifted


def count_second_level_aggregation_nodes(G: nx.DiGraph, matched_nodes: set[Any]) -> set[Any]:
    aggregation_nodes = set()
    for node in matched_nodes:
        for e_node in G.successors(node):
            edge_1 = G.edges[node, e_node]
            if edge_1.get("type") != "T":
                continue
            for aggregation_node in G.successors(e_node):
                edge_2 = G.edges[e_node, aggregation_node]
                if edge_2.get("type") == "T" and G.nodes[aggregation_node].get("type") == "AggregationNode":
                    aggregation_nodes.add(aggregation_node)
    return aggregation_nodes
