from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx

from .flexible_search import FlexibleMatch
from .graph_space import GraphSpaceV2


@dataclass(frozen=True)
class GlueStats:
    ea_nodes: int
    mp_edges: int
    ea_edges: int


def build_graph_space(memory: nx.Graph, pattern: nx.Graph) -> tuple[GraphSpaceV2, Any]:
    space = GraphSpaceV2()
    space.add_memory_graph(memory)
    pattern_id = space.add_pattern(pattern)
    return space, pattern_id


def glue_matches(space: GraphSpaceV2, pattern_id: Any, matches: list[FlexibleMatch]) -> GlueStats:
    pattern_node_map = space.NC.pattern2nodes[pattern_id]

    mp_edges = 0
    ea_edges = 0
    for match_index, match in enumerate(matches):
        ea_id = space.add_ea(match_index)
        mp_type = f"Mp_{match_index}"

        for memory_node in match.path:
            space.graph.add_edge(memory_node, ea_id, type="T", role="Ea", match_index=match_index)
            ea_edges += 1
        space.graph.add_edge(ea_id, pattern_id, type="T", role="Ea", match_index=match_index)
        ea_edges += 1

        for pattern_node, memory_node_or_nodes in match.mapping.items():
            pattern_copy = pattern_node_map[pattern_node]
            memory_nodes = _as_tuple(memory_node_or_nodes)
            for memory_node in memory_nodes:
                space.graph.add_edge(memory_node, pattern_copy, type=mp_type, role="Mp", match_index=match_index)
                mp_edges += 1

    return GlueStats(ea_nodes=len(matches), mp_edges=mp_edges, ea_edges=ea_edges)


def count_glue_edges(space: GraphSpaceV2) -> GlueStats:
    ea_nodes = sum(1 for _, data in space.graph.nodes(data=True) if data.get("type") == "$Ea")
    mp_edges = 0
    ea_edges = 0
    for _, _, data in space.graph.edges(data=True):
        if data.get("role") == "Mp":
            mp_edges += 1
        if data.get("role") == "Ea":
            ea_edges += 1
    return GlueStats(ea_nodes=ea_nodes, mp_edges=mp_edges, ea_edges=ea_edges)


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if isinstance(value, tuple):
        return value
    return (value,)
