from __future__ import annotations

from typing import Any

from .graph_storage import GraphStorage


class EvaluatorManager:
    def __init__(self, storage: GraphStorage) -> None:
        self.storage = storage

    def store_evaluation(self, *, agent: str, target_node_id: str, score: float, message: str, local_only: bool = True) -> str:
        eval_id = self.storage.add_node(
            type="evaluation",
            label=f"{agent}:{score}",
            agent=agent,
            score=float(score),
            message=message,
            local_only=local_only,
        )
        self.storage.add_edge(eval_id, target_node_id, type="evaluated")
        return eval_id

    def latest_score(self) -> float | None:
        evaluations = self.storage.nodes_by_type("evaluation")
        if not evaluations:
            return None
        return float(evaluations[-1][1].get("score", 0.0))

