from __future__ import annotations

from collections import deque
import random
from typing import Any, Iterable

import networkx as nx


def _resolve_func_node(graph: nx.DiGraph, func_node: Any) -> Any:
    if func_node in graph:
        return func_node
    for node, data in graph.nodes(data=True):
        if data.get("type") == "func" and data.get("label") == func_node:
            return node
    raise KeyError(f"Function node not found: {func_node}")


def get_f_output(
    graph: nx.DiGraph,
    func_node: Any,
    list_nodes: Iterable[Any] | str = "All",
) -> nx.DiGraph:
    func_node = _resolve_func_node(graph, func_node)
    selected_nodes = None if list_nodes == "All" else set(list_nodes)
    transform_nodes = set()

    for occurrence_node in graph.predecessors(func_node):
        occurrence_edge = graph.edges[occurrence_node, func_node]
        occurrence_data = graph.nodes[occurrence_node]
        if occurrence_edge.get("type") != "T" or occurrence_data.get("type") != "$E":
            continue
        if occurrence_data.get("func") != func_node:
            continue
        source = occurrence_data.get("source")
        target = occurrence_data.get("target")
        if selected_nodes is not None and source not in selected_nodes and target not in selected_nodes:
            continue

        for transform_node in graph.predecessors(occurrence_node):
            transform_edge = graph.edges[transform_node, occurrence_node]
            transform_data = graph.nodes[transform_node]
            if transform_edge.get("type") == "T" and transform_data.get("type") == "$T":
                transform_nodes.add(transform_node)

    output_nodes = set()
    for transform_node in transform_nodes:
        for child in graph.successors(transform_node):
            edge_data = graph.edges[transform_node, child]
            if edge_data.get("type") == "Tr":
                output_nodes.add(child)

    queue = deque(output_nodes)
    while queue:
        node = queue.popleft()
        for successor in graph.successors(node):
            edge_data = graph.edges[node, successor]
            if edge_data.get("type") == "Tr":
                continue
            if successor not in output_nodes:
                output_nodes.add(successor)
                queue.append(successor)

    output = nx.DiGraph()
    for node in output_nodes:
        output.add_node(node, **dict(graph.nodes[node]))

    for source, target, data in graph.edges(data=True):
        if source in output_nodes and target in output_nodes and data.get("type") != "Tr":
            output.add_edge(source, target, **dict(data))

    return output


def local_subg(
    graph: nx.DiGraph,
    node_list: Iterable[Any] | Any | None = None,
    depth: int = 5,
    lim_nodes: int | None = 10,
    seed: int | None = None,
) -> nx.DiGraph:
    if graph.number_of_nodes() == 0:
        return graph.copy()

    rng = random.Random(seed)
    if node_list is None:
        start_nodes = [rng.choice(list(graph.nodes))]
    elif isinstance(node_list, (str, bytes)) or node_list in graph:
        start_nodes = [node_list]
    else:
        start_nodes = list(node_list)

    visited = set(start_nodes)
    stack = [(node, 0) for node in start_nodes if node in graph]

    while stack:
        node, current_depth = stack.pop()
        if current_depth >= depth:
            continue
        successors = list(graph.successors(node))
        predecessors = list(graph.predecessors(node))
        if lim_nodes is not None:
            if len(successors) > lim_nodes:
                successors = rng.sample(successors, lim_nodes)
            if len(predecessors) > lim_nodes:
                predecessors = rng.sample(predecessors, lim_nodes)
        neighbors = set(successors) | set(predecessors)
        for neighbor in neighbors:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            stack.append((neighbor, current_depth + 1))

    return graph.subgraph(visited).copy()
