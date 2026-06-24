from __future__ import annotations

from typing import Any

from .graph_storage import GraphStorage


class Verifier:
    def __init__(self, storage: GraphStorage) -> None:
        self.storage = storage

    def verify_env_action(self, action: int, legal_actions: list[int], energy: int) -> tuple[bool, str]:
        if energy <= 0:
            return False, "energy is zero"
        if action not in legal_actions:
            return False, f"illegal action {action}"
        return True, "ok"

    def verify_memory_command(self, command: dict[str, Any], energy: int) -> tuple[bool, str]:
        if energy <= 0:
            return False, "energy is zero"
        selector = command.get("target_selector", {})
        for node_id in selector.get("node_ids", []):
            if str(node_id) not in self.storage.graph["nodes_collection"]:
                return False, f"missing memory target {node_id}"
        return True, "ok"

    def verify_memory_patch(self, patch: dict[str, Any], protected_types: set[str] | None = None) -> tuple[bool, str]:
        protected_types = protected_types or {"start", "agent"}
        for node_id in patch.get("deprecate_nodes", []):
            if str(node_id) not in self.storage.graph["nodes_collection"]:
                return False, f"missing node {node_id}"
            if self.storage.node(str(node_id)).get("type") in protected_types:
                return False, f"cannot deprecate protected node {node_id}"
        return True, "ok"

