from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx


WILDCARD = "$X"


@dataclass(frozen=True)
class PatternMatch:
    mapping: dict[Any, Any]

    @property
    def graph_nodes(self) -> set[Any]:
        return set(self.mapping.values())


Matcher = Callable[[nx.Graph, nx.Graph, dict[Any, Any]], bool]


def next_named_node(G: nx.Graph, prefix: str) -> str:
    index = 0
    while f"{prefix}{index}" in G:
        index += 1
    return f"{prefix}{index}"


def edge_attr_options(G: nx.DiGraph, source: Any, target: Any) -> list[dict[str, Any]]:
    data = G.get_edge_data(source, target, default={})
    if isinstance(G, nx.MultiDiGraph):
        return [dict(item) for item in data.values()]
    return [dict(data)] if data else [{}]


def merged_edge_attrs(
    incoming_options: list[dict[str, Any]],
    outgoing_options: list[dict[str, Any]],
) -> dict[str, Any]:
    for incoming in incoming_options:
        for outgoing in outgoing_options:
            if incoming == outgoing:
                return dict(incoming)
    attrs = {}
    if incoming_options:
        attrs.update(incoming_options[0])
    if outgoing_options:
        attrs.update(outgoing_options[0])
    return attrs
