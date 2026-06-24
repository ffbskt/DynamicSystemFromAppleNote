from __future__ import annotations

import json
from typing import Any


UPPER_CONTEXT = (
    "We play in an RL environment with actions 0,1,2,3. Make steps to get maximum "
    "reward across games and sessions. Memory is limited and costs energy. Each "
    "action costs energy. Energy recovers after environment reward. Make RL subgoal, "
    "solution prediction, memory transformation ideas, and predicted steps."
)


class PromptBuilder:
    def upper_planner(self, payload: dict[str, Any]) -> str:
        schema = {
            "rl_subgoal": "short concrete subgoal",
            "rl_strategy_prediction": "how to solve this environment",
            "memory_subgoal": "what memory should improve",
            "recommended_memory_ops": [{"op": "compress|summarize|merge|deprecate|promote_rule", "target": "node selector", "reason": "why"}],
            "expected_steps": {"rl_steps": 0, "memory_steps": 0},
            "risk": "main uncertainty",
            "success_criteria": "how evaluators know progress happened",
        }
        return self._json_prompt("upper_planner", UPPER_CONTEXT, payload, schema)

    def rl_action(self, payload: dict[str, Any]) -> str:
        schema = {
            "action_type": "env_action",
            "action": "0|1|2|3",
            "confidence": 0.0,
            "reason": "evidence-based reason",
            "used_memory_node_ids": [],
        }
        return self._json_prompt("rl_action_agent", "Choose exactly one legal environment action.", payload, schema)

    def rl_evaluator(self, payload: dict[str, Any]) -> str:
        schema = {
            "local_score": 0.0,
            "message": "short action quality message",
            "credit_assignment": {"action_quality": "low|medium|high", "memory_helpfulness": "bad|unknown|helpful", "risk": "low|medium|high"},
        }
        return self._json_prompt("rl_evaluator", "Evaluate the previous RL action. Do not change energy.", payload, schema)

    def memory_action(self, payload: dict[str, Any]) -> str:
        schema = {
            "action_type": "memory_action",
            "operation": "compress|summarize|merge|deprecate|promote_rule",
            "target_selector": {"type": "nodes", "node_ids": []},
            "intended_result": "what should change",
            "reason": "why this is worth energy",
            "expected_value": 0.0,
        }
        return self._json_prompt("memory_action_agent", "Choose one memory edit command, not the final patch.", payload, schema)

    def memory_edit(self, payload: dict[str, Any]) -> str:
        schema = {
            "memory_patch": {
                "create_nodes": [{"type": "memory_item", "label": "short label", "body": "compact faithful memory"}],
                "create_edges": [{"source": "memory_rule_new", "target": "source_node_id", "type": "derived_from"}],
                "deprecate_nodes": [],
            }
        }
        return self._json_prompt("memory_editor", "Create a patch only for selected memory nodes.", payload, schema)

    def memory_evaluator(self, payload: dict[str, Any]) -> str:
        schema = {
            "local_score": 0.0,
            "accept_patch": True,
            "message": "why patch is accepted or rejected",
            "risks": [],
            "tags": [],
        }
        return self._json_prompt("memory_evaluator", "Evaluate memory patch quality. Do not change energy.", payload, schema)

    def _json_prompt(self, role: str, instruction: str, payload: dict[str, Any], schema: dict[str, Any]) -> str:
        body = {
            "role": role,
            "instruction": instruction,
            "state": payload,
            "return_json_only_with_schema": schema,
        }
        return json.dumps(body, indent=2, sort_keys=True)

