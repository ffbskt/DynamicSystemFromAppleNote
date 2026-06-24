from __future__ import annotations

from typing import Any

from .agent_registry import AgentRegistry
from .graph_storage import GraphStorage


class ExecutionEngine:
    """Executes function nodes along control_next edges and records outputs."""

    def __init__(self, storage: GraphStorage, registry: AgentRegistry) -> None:
        self.storage = storage
        self.registry = registry

    def next_control_node(self, node_id: str) -> str | None:
        edges = self.storage.outgoing(node_id, "control_next")
        if not edges:
            return None
        return edges[0][1]["target"]

    def run_node(self, node_id: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        node = self.storage.node(node_id)
        if node.get("type") != "function":
            raise ValueError(f"node {node_id} is not a function node")
        function = self.registry.get(node["function"])
        result = function(context or {}, self.storage)
        result_node_id = self.storage.add_node(
            type=result.get("type", "result"),
            label=result.get("label", node["label"] + "_result"),
            body=result.get("body", result),
            function_node=node_id,
        )
        self.storage.add_edge(node_id, result_node_id, type="output_of")
        return {"node_id": result_node_id, "result": result}

    def run_from(self, start_node_id: str, *, max_nodes: int = 100, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        current = start_node_id
        outputs = []
        for _ in range(max_nodes):
            next_node = self.next_control_node(current)
            if next_node is None:
                break
            current = next_node
            if self.storage.node(current).get("type") == "function":
                outputs.append(self.run_node(current, context=context))
        return outputs

