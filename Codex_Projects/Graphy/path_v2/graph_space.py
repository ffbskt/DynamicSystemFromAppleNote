from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx


class NodeCollectionV2:
    def __init__(self) -> None:
        self.nodes: dict[Any, dict[str, Any]] = {}
        self.type2nodes: dict[str, list[Any]] = defaultdict(list)
        self.label2nodes: dict[str, list[Any]] = defaultdict(list)
        self.pattern2nodes: dict[Any, dict[Any, Any]] = {}
        self._next_pattern_id = 0
        self._next_ea_id = 0

    def add_existing_node(self, node_id: Any, data: dict[str, Any]) -> Any:
        self.nodes[node_id] = dict(data)
        if "type" in data:
            self.type2nodes[str(data["type"])].append(node_id)
        if "label" in data:
            self.label2nodes[str(data["label"])].append(node_id)
        return node_id

    def next_pattern_id(self) -> int:
        pattern_id = self._next_pattern_id
        self._next_pattern_id += 1
        return pattern_id

    def next_ea_id(self) -> int:
        ea_id = self._next_ea_id
        self._next_ea_id += 1
        return ea_id


class GraphSpaceV2:
    def __init__(self) -> None:
        self.NC = NodeCollectionV2()
        self.graph = nx.MultiDiGraph()
        self.G_base = self.graph

    def add_memory_graph(self, memory: nx.Graph) -> None:
        for node, data in memory.nodes(data=True):
            self.add_node(node, dict(data))
        for source, target, data in memory.edges(data=True):
            self.graph.add_edge(source, target, type=str(data.get("type", "N")), **_edge_attrs(data))

    def add_node(self, node_id: Any, data: dict[str, Any]) -> Any:
        self.NC.add_existing_node(node_id, data)
        self.graph.add_node(node_id, **dict(data))
        return node_id

    def add_pattern(self, pattern: nx.Graph) -> Any:
        pattern_index = self.NC.next_pattern_id()
        ep_id = f"$Ep:{pattern_index}"
        self.add_node(ep_id, {"label": "$Ep", "type": "$Ep", "pattern_index": pattern_index})

        node_map = {}
        for original_node, data in pattern.nodes(data=True):
            copied_id = f"p:{pattern_index}:{original_node}"
            node_map[original_node] = copied_id
            self.add_node(copied_id, {**dict(data), "pattern_index": pattern_index, "pattern_key": original_node})
            self.graph.add_edge(ep_id, copied_id, type="T", role="pattern")

        for source, target, data in pattern.edges(data=True):
            self.graph.add_edge(node_map[source], node_map[target], type=str(data.get("type", "N")), **_edge_attrs(data))

        self.NC.pattern2nodes[ep_id] = node_map
        return ep_id

    def add_ea(self, match_index: int) -> Any:
        ea_id = f"$Ea:{self.NC.next_ea_id()}"
        self.add_node(ea_id, {"label": "$Ea", "type": "$Ea", "match_index": match_index})
        return ea_id


def _edge_attrs(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key != "type"}
