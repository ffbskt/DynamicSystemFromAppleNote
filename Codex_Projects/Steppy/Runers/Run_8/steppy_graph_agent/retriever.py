from __future__ import annotations

from typing import Any

from .graph_storage import GraphStorage


class Retriever:
    def __init__(self, storage: GraphStorage) -> None:
        self.storage = storage

    def recent_steps(self, count: int = 3) -> list[dict[str, Any]]:
        steps = [(node_id, node) for node_id, node in self.storage.nodes_by_type("step") if "index" in node]
        steps.sort(key=lambda item: int(item[1]["index"]))
        return [dict(node, node_id=node_id) for node_id, node in steps[-count:]]

    def active_memory(self, limit: int = 10) -> list[dict[str, Any]]:
        memories = []
        for node_id, node in self.storage.nodes_by_type("memory_item", active_only=True):
            memories.append(dict(node, node_id=node_id))
        memories.sort(key=lambda node: (float(node.get("score", 0)), str(node.get("created_at_step", ""))), reverse=True)
        return memories[:limit]

    def by_visibility(self, agent_name: str) -> dict[str, dict[str, Any]]:
        return self.storage.visible_nodes_for(agent_name)

