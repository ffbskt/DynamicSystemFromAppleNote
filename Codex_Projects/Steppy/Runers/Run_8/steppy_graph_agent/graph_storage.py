from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any


class GraphStorage:
    """Small typed graph store using the Run_6-style JSON shape."""

    def __init__(self, graph: dict[str, Any] | None = None) -> None:
        self.graph = graph or {
            "nodes_collection": {},
            "edges_collection": {},
            "meta": {"next_node_id": 0, "next_edge_id": 0},
        }
        self.graph.setdefault("nodes_collection", {})
        self.graph.setdefault("edges_collection", {})
        self.graph.setdefault("meta", {})
        self.graph["meta"].setdefault("next_node_id", self._next_numeric_id("nodes_collection"))
        self.graph["meta"].setdefault("next_edge_id", self._next_numeric_id("edges_collection"))

    def _next_numeric_id(self, collection_name: str) -> int:
        ids = [int(key) for key in self.graph.get(collection_name, {}) if str(key).isdigit()]
        return max(ids, default=-1) + 1

    def add_node(self, *, type: str, label: str, **data: Any) -> str:
        node_id = str(self.graph["meta"]["next_node_id"])
        self.graph["meta"]["next_node_id"] += 1
        node = {"type": type, "label": str(label)}
        node.update(data)
        self.graph["nodes_collection"][node_id] = node
        return node_id

    def add_edge(self, source: str, target: str, *, type: str, **data: Any) -> str:
        if source not in self.graph["nodes_collection"]:
            raise KeyError(f"missing source node: {source}")
        if target not in self.graph["nodes_collection"]:
            raise KeyError(f"missing target node: {target}")
        edge_id = str(self.graph["meta"]["next_edge_id"])
        self.graph["meta"]["next_edge_id"] += 1
        edge = {"source": str(source), "target": str(target), "type": type}
        edge.update(data)
        self.graph["edges_collection"][edge_id] = edge
        return edge_id

    def node(self, node_id: str) -> dict[str, Any]:
        return self.graph["nodes_collection"][str(node_id)]

    def nodes_by_type(self, type_name: str, *, active_only: bool = False) -> list[tuple[str, dict[str, Any]]]:
        items = []
        for node_id, node in self.graph["nodes_collection"].items():
            if node.get("type") != type_name:
                continue
            if active_only and node.get("active") is False:
                continue
            items.append((node_id, node))
        return items

    def outgoing(self, node_id: str, edge_type: str | None = None) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for edge_id, edge in self.graph["edges_collection"].items():
            if edge.get("source") != str(node_id):
                continue
            if edge_type is not None and edge.get("type") != edge_type:
                continue
            out.append((edge_id, edge))
        return out

    def incoming(self, node_id: str, edge_type: str | None = None) -> list[tuple[str, dict[str, Any]]]:
        inc = []
        for edge_id, edge in self.graph["edges_collection"].items():
            if edge.get("target") != str(node_id):
                continue
            if edge_type is not None and edge.get("type") != edge_type:
                continue
            inc.append((edge_id, edge))
        return inc

    def create_version(self, old_node_id: str, *, type: str, label: str, **data: Any) -> str:
        new_node_id = self.add_node(type=type, label=label, **data)
        self.add_edge(new_node_id, old_node_id, type="previous_version")
        self.node(old_node_id)["active"] = False
        self.node(new_node_id)["active"] = True
        return new_node_id

    def visible_nodes_for(self, agent_name: str) -> dict[str, dict[str, Any]]:
        visible = {}
        for node_id, node in self.graph["nodes_collection"].items():
            visible_to = node.get("visible_to")
            hidden_from = set(node.get("hidden_from", []))
            if agent_name in hidden_from:
                continue
            if visible_to is None or agent_name in set(visible_to) or "*" in set(visible_to):
                visible[node_id] = deepcopy(node)
        return visible

    def dump(self) -> dict[str, Any]:
        return deepcopy(self.graph)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.graph, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "GraphStorage":
        return cls(json.loads(path.read_text(encoding="utf-8")))

