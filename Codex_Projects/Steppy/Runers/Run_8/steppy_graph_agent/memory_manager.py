from __future__ import annotations

from typing import Any

from .graph_storage import GraphStorage


class MemoryManager:
    def __init__(self, storage: GraphStorage) -> None:
        self.storage = storage

    def last_steps(self, count: int = 3) -> list[dict[str, Any]]:
        steps = [
            (node_id, node)
            for node_id, node in self.storage.nodes_by_type("step")
            if "index" in node
        ]
        steps.sort(key=lambda item: int(item[1]["index"]))
        return [dict(node, node_id=node_id) for node_id, node in steps[-count:]]

    def active_memory_text(self) -> str:
        parts = []
        for node_id, node in self.storage.nodes_by_type("memory_item", active_only=True):
            parts.append(f"{node_id}: {node.get('body', node.get('label', ''))}")
        return "\n".join(parts)

    def apply_patch(self, patch: dict[str, Any], *, source_action_node_id: str | None = None) -> dict[str, list[str]]:
        created_nodes: list[str] = []
        created_edges: list[str] = []
        deprecated: list[str] = []

        for node in patch.get("create_nodes", []):
            node_type = node.get("type", "memory_item")
            label = node.get("label") or node.get("body") or node_type
            payload = dict(node)
            payload.pop("type", None)
            payload.pop("label", None)
            payload.setdefault("active", True)
            new_id = self.storage.add_node(type=node_type, label=label, **payload)
            created_nodes.append(new_id)
            if source_action_node_id is not None:
                created_edges.append(self.storage.add_edge(new_id, source_action_node_id, type="derived_from"))

        for edge in patch.get("create_edges", []):
            source = edge["source"]
            target = edge["target"]
            if source == "memory_rule_new" and created_nodes:
                source = created_nodes[-1]
            payload = dict(edge)
            edge_type = payload.pop("type", "related_to")
            payload.pop("source", None)
            payload.pop("target", None)
            created_edges.append(self.storage.add_edge(str(source), str(target), type=edge_type, **payload))

        for node_id in patch.get("deprecate_nodes", []):
            if str(node_id) in self.storage.graph["nodes_collection"]:
                self.storage.node(str(node_id))["active"] = False
                deprecated.append(str(node_id))

        return {"created_nodes": created_nodes, "created_edges": created_edges, "deprecated_nodes": deprecated}

