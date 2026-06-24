from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx


class NodeCollection:
    def __init__(self) -> None:
        self.nodes_collection: dict[int, dict[str, Any]] = {}
        self.type2nodes: defaultdict[Any, list[int]] = defaultdict(list)
        self.label2nodes: defaultdict[Any, list[int]] = defaultdict(list)
        self.pattern2nodes: defaultdict[int, list[int]] = defaultdict(list)

    def __getitem__(self, key: int) -> dict[str, Any]:
        return self.nodes_collection[key]

    def __contains__(self, key: int) -> bool:
        return key in self.nodes_collection

    def __len__(self) -> int:
        return len(self.nodes_collection)

    def add_new_node(self, node_data: dict[str, Any]) -> int:
        node_id = len(self.nodes_collection)
        data = dict(node_data)
        self.nodes_collection[node_id] = data
        if "type" in data:
            self.type2nodes[data["type"]].append(node_id)
        if "label" in data:
            self.label2nodes[data["label"]].append(node_id)
        return node_id

    def add_pattern_nodes(self, pattern_nodes: list[int]) -> int:
        pattern_id = self.add_new_node({"label": "$Ep", "type": "$Ep"})
        self.pattern2nodes[pattern_id].extend(pattern_nodes)
        return pattern_id


class Model:
    def __init__(self) -> None:
        self.NC = NodeCollection()
        self.G_base = nx.DiGraph()
        self.G_current = self.G_base.copy()

    def _add_node(self, graph: nx.DiGraph, node_data: dict[str, Any]) -> int:
        node_id = self.NC.add_new_node(node_data)
        graph.add_node(node_id, **dict(node_data))
        return node_id

    def add_node(self, label: Any, type: Any = "node", **attrs: Any) -> int:
        node_id = self._add_node(self.G_base, {"label": str(label), "type": str(type), **attrs})
        self.G_current = self.G_base.copy()
        return node_id

    def add_edge(self, source: Any, target: Any, type: Any = "N", **attrs: Any) -> None:
        self.G_base.add_edge(source, target, type=str(type), **attrs)
        self.G_current = self.G_base.copy()

    def add_graph(self, graph: nx.DiGraph | None) -> list[int]:
        if graph is None:
            return []

        node_map = {
            old_id: self.NC.add_new_node(dict(data))
            for old_id, data in graph.nodes(data=True)
        }
        copied = nx.relabel_nodes(graph, node_map, copy=True)
        self.G_base.add_nodes_from(copied.nodes(data=True))
        self.G_base.add_edges_from(copied.edges(data=True))
        self.G_current = self.G_base.copy()
        return list(node_map.values())

    def add_pattern(self, pattern: nx.DiGraph) -> int:
        pattern_nodes = self.add_graph(pattern)
        pattern_id = self.NC.add_pattern_nodes(pattern_nodes)
        self.G_base.add_node(pattern_id, **self.NC[pattern_id])
        self.G_base.add_edges_from((pattern_id, node_id, {"type": "T"}) for node_id in pattern_nodes)
        self.G_current = self.G_base.copy()
        return pattern_id
