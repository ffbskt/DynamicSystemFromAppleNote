from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Union

import networkx as nx

from matcher import attr_match, loop_path_matcher, wildcard_matcher

Matcher = Callable[[nx.Graph, nx.Graph, dict[Any, Any]], bool]
PathMatcher = Callable[[nx.Graph, nx.Graph, dict[Any, Any], Union[list[Any], tuple[Any, ...]]], bool]


@dataclass(frozen=True)
class PatternMatch:
    mapping: dict[Any, Any]


@dataclass(frozen=True)
class PathFamilyMatch:
    mapping: dict[Any, Any]
    path: tuple[Any, ...]
    repetitions: int


def find_pattern(
    graph: nx.Graph,
    subgraph: nx.Graph,
    matcher: Matcher = wildcard_matcher,
) -> list[PatternMatch]:
    graph_matcher = nx.algorithms.isomorphism.DiGraphMatcher(
        graph,
        subgraph,
        node_match=lambda _graph_data, _pattern_data: True,
        edge_match=lambda _graph_data, _pattern_data: True,
    )
    

    matches = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for graph_to_pattern in graph_matcher.subgraph_isomorphisms_iter():
        mapping = {pattern_node: graph_node for graph_node, pattern_node in graph_to_pattern.items()}
        if not matcher(graph, subgraph, mapping):
            continue
        key = tuple(sorted((str(pattern_node), str(graph_node)) for pattern_node, graph_node in mapping.items()))
        if key in seen:
            continue
        seen.add(key)
        matches.append(PatternMatch(mapping))
    return matches


def find_loop_paths(
    graph: nx.Graph,
    subgraph: nx.Graph,
    matcher: PathMatcher = loop_path_matcher,
    *,
    min_repetitions: int = 1,
    max_repetitions: int = 3,
) -> list[PathFamilyMatch]:
    """Expand a one-node self-loop pattern into finite repeated paths.

    A pattern `a -N> a` over a graph node with the same self-loop produces:
    repetitions=1 -> (a, a), repetitions=2 -> (a, a, a), and so on.
    """
    if min_repetitions < 1:
        raise ValueError("min_repetitions must be >= 1")
    if max_repetitions < min_repetitions:
        raise ValueError("max_repetitions must be >= min_repetitions")
    if len(subgraph.nodes) != 1:
        raise ValueError("loop path patterns must contain exactly one node")

    pattern_node = next(iter(subgraph.nodes))
    self_edges = [
        (source, target)
        for source, target in subgraph.edges
        if source == pattern_node and target == pattern_node
    ]
    if len(self_edges) != 1:
        raise ValueError("loop path patterns must contain exactly one self-loop edge")

    matches = []
    for graph_node in graph.nodes:
        mapping = {pattern_node: graph_node}
        for repetitions in range(min_repetitions, max_repetitions + 1):
            path = tuple(graph_node for _ in range(repetitions + 1))
            if matcher(graph, subgraph, mapping, path):
                matches.append(PathFamilyMatch(mapping, path, repetitions))
    return matches


def find_path_family(
    graph: nx.Graph,
    subgraph: nx.Graph,
    *,
    max_length: int = 20,
    edge_type: str = "N",
) -> list[PathFamilyMatch]:
    """Find paths for a pattern shaped as `start -> $X`, `$X -> $X`, `$X -> end`.

    The loop node means "zero or more middle nodes that match this node".
    Search stops when the end pattern node is first reached, so a path like
    `act1 -> obs -> done -> act2 -> ...` is returned only through `act2`.
    """
    start_pattern, loop_pattern, end_pattern = _path_family_pattern_nodes(subgraph)
    matches: list[PathFamilyMatch] = []

    for start_node in graph.nodes:
        if not _node_matches(graph, start_node, subgraph, start_pattern):
            continue
        stack = [(start_node, (start_node,))]
        while stack:
            current, path = stack.pop()
            if len(path) >= max_length:
                continue
            for target in _semantic_successors(graph, current, edge_type):
                next_path = path + (target,)
                if _node_matches(graph, target, subgraph, end_pattern):
                    matches.append(
                        PathFamilyMatch(
                            {
                                start_pattern: start_node,
                                loop_pattern: next_path[1:-1],
                                end_pattern: target,
                            },
                            next_path,
                            max(len(next_path) - 2, 0),
                        )
                    )
                    continue
                if _node_matches(graph, target, subgraph, loop_pattern):
                    stack.append((target, next_path))
    return matches


def _path_family_pattern_nodes(subgraph: nx.Graph) -> tuple[Any, Any, Any]:
    loop_nodes = [node for node in subgraph.nodes if subgraph.has_edge(node, node)]
    if len(loop_nodes) != 1:
        raise ValueError("path family pattern must contain exactly one self-loop node")
    loop_node = loop_nodes[0]
    start_nodes = [
        source
        for source, target in subgraph.edges
        if target == loop_node and source != loop_node
    ]
    end_nodes = [
        target
        for source, target in subgraph.edges
        if source == loop_node and target != loop_node
    ]
    if len(start_nodes) != 1 or len(end_nodes) != 1:
        raise ValueError("path family pattern must be shaped as start -> loop -> end")
    return start_nodes[0], loop_node, end_nodes[0]


def _node_matches(graph: nx.Graph, graph_node: Any, pattern: nx.Graph, pattern_node: Any) -> bool:
    graph_data = graph.nodes[graph_node]
    pattern_data = pattern.nodes[pattern_node]
    return all(attr_match(pattern_value, graph_data.get(key)) for key, pattern_value in pattern_data.items())


def _semantic_successors(graph: nx.Graph, node: Any, edge_type: str) -> list[Any]:
    return [
        target
        for _, target, data in graph.out_edges(node, data=True)
        if data.get("type") == edge_type
    ]
