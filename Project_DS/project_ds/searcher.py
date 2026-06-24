from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from .matcher import wildcard_matcher

Matcher = Callable[[nx.Graph, nx.Graph, dict[Any, Any]], bool]


@dataclass(frozen=True)
class PatternMatch:
    mapping: dict[Any, Any]


def find_pattern(
    graph: nx.Graph,
    pattern: nx.Graph,
    matcher: Matcher = wildcard_matcher,
) -> list[PatternMatch]:
    graph_matcher = nx.algorithms.isomorphism.DiGraphMatcher(
        graph,
        pattern,
        node_match=lambda _graph_data, _pattern_data: True,
        edge_match=lambda _graph_data, _pattern_data: True,
    )

    matches: list[PatternMatch] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for graph_to_pattern in graph_matcher.subgraph_isomorphisms_iter():
        mapping = {pattern_node: graph_node for graph_node, pattern_node in graph_to_pattern.items()}
        if not matcher(graph, pattern, mapping):
            continue
        key = tuple(sorted((str(pattern_node), str(graph_node)) for pattern_node, graph_node in mapping.items()))
        if key in seen:
            continue
        seen.add(key)
        matches.append(PatternMatch(mapping))
    return matches
