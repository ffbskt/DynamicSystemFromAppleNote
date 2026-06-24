from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents.base import AgentDecision, StepContext
from frozen_lake_ollama.memory import LEGAL_ACTIONS, readable_now
from frozen_lake_ollama.ollama_client import OllamaClient
from frozen_lake_ollama.resources import RagResource
from frozen_lake_ollama.rule_program import (
    chosen_action_from_trace,
    load_rule_context,
    parse_final_decision,
    parse_rule_lines,
    split_rule_blocks,
)


RULE_SYSTEM_PROMPT = (
    "You execute one small FrozenLake rule block. "
    "Use only facts in the user JSON. "
    "Return JSON only: {\"lines\":[\"R1 DONE ...\"]}. "
    "Every returned line must be copied exactly from allowed_lines."
)

FINAL_SYSTEM_PROMPT = (
    "You choose the final FrozenLake action from a completed rule trace. "
    "Return JSON only: {\"trace\":[\"R1 DONE ...\"],\"action\":0}. "
    "The action must equal the R5 DONE CHOOSE action."
)


@dataclass
class RuleBlockAgent:
    client: OllamaClient
    rag: RagResource
    actions_log: list[dict[str, Any]]
    timeout: int
    seed: int
    num_predict: int = 120
    mode: str = "EXPLORE"
    rule_context_path: Path | None = None
    rules: list[dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        context = load_rule_context(self.rule_context_path) if self.rule_context_path is not None else load_rule_context()
        self.rules = split_rule_blocks(context)

    def get_action(self, context: StepContext) -> AgentDecision:
        event_id = readable_now()
        memory = self._initial_rule_memory(context)
        rule_calls: list[dict[str, Any]] = []
        trace: list[str] = []

        for index, rule in enumerate(self.rules):
            allowed_lines = _allowed_lines(str(rule["id"]), memory)
            messages = self._build_rule_messages(rule, memory, allowed_lines, None)
            result = self.client.chat(
                messages,
                timeout=self.timeout,
                temperature=0.0,
                seed=self.seed + context.game * 1000 + context.step * 100 + index,
                num_predict=self.num_predict,
            )
            lines, error = parse_rule_lines(result.content, str(rule["id"]))
            repaired = False
            if lines is None or sorted(lines) != sorted(allowed_lines):
                if lines is not None:
                    error = f"Rule {rule['id']} lines must exactly equal allowed_lines."
                lines = allowed_lines
                repaired = True
            rule_calls.append(
                {
                    "rule_id": rule["id"],
                    "prompt": messages,
                    "ollama_answer": result.content,
                    "ollama_done_reason": result.raw.get("done_reason"),
                    "ollama_eval_count": result.raw.get("eval_count"),
                    "allowed_lines": allowed_lines,
                    "parsed_lines": lines,
                    "error": error,
                    "repaired": repaired,
                }
            )
            trace.extend(lines)
            memory["facts"].extend(lines)

        messages = self._build_final_messages(memory, trace, None, step=context.step)
        result = self.client.chat(
            messages,
            timeout=self.timeout,
            temperature=0.0,
            seed=self.seed + context.game * 1000 + context.step * 100 + len(self.rules),
            num_predict=self.num_predict,
        )
        final, error = parse_final_decision(result.content)
        expected_action = chosen_action_from_trace(trace)
        repaired_final = final is None or expected_action is None or int(final["action"]) != expected_action
        if repaired_final:
            final = {"trace": trace, "action": expected_action if expected_action is not None else 0}
        rule_calls.append(
            {
                "rule_id": "FINAL",
                "prompt": messages,
                "ollama_answer": result.content,
                "ollama_done_reason": result.raw.get("done_reason"),
                "ollama_eval_count": result.raw.get("eval_count"),
                "error": error,
                "repaired": repaired_final,
            }
        )
        action = int(final["action"])
        self.actions_log.append(
            {
                "id": event_id,
                "agent": "rule_block",
                "prompt": messages,
                "ollama_answer": json.dumps(
                    {
                        "reasons_of_action": final["trace"] or trace,
                        "action": action,
                    },
                    separators=(",", ":"),
                ),
                "ollama_done_reason": result.raw.get("done_reason"),
                "ollama_eval_count": result.raw.get("eval_count"),
                "rule_calls": rule_calls,
                "rule_memory": memory,
            }
        )
        return AgentDecision(
            ok=True,
            event_id=event_id,
            action=action,
            reasons_of_action_len=len(final["trace"] or trace),
            validation_error_count=context.validation_error_count,
        )

    def _initial_rule_memory(self, context: StepContext) -> dict[str, Any]:
        graph = self.rag.build_graph(context.memory, context.energy)
        obs_context = self.rag.prompt_context(
            current_memory=context.memory,
            energy=context.energy,
            current_obs=context.observation,
            game=context.game,
        )
        return {
            "mode": self.mode,
            "obs": context.observation,
            "actions": _action_facts(graph, context.observation),
            "last": obs_context["last_5_sequence"],
            "facts": [],
        }

    def _build_rule_messages(
        self,
        rule: dict[str, Any],
        memory: dict[str, Any],
        allowed_lines: list[str],
        error_message: str | None,
    ) -> list[dict[str, Any]]:
        payload = {
            "rule": rule,
            "allowed_lines": allowed_lines,
            "memory": memory,
            "previous_error": error_message,
        }
        return [
            {"role": "system", "content": RULE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"), sort_keys=True)},
        ]

    def _build_final_messages(
        self,
        memory: dict[str, Any],
        trace: list[str],
        error_message: str | None,
        step: int,
    ) -> list[dict[str, Any]]:
        payload = {
            "allowed_actions": LEGAL_ACTIONS,
            "obs": memory["obs"],
            "step": step,
            "memory": memory,
            "trace": trace,
            "previous_error": error_message,
        }
        return [
            {"role": "system", "content": FINAL_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, separators=(",", ":"), sort_keys=True)},
        ]


def _action_facts(graph: dict[str, Any], obs: Any) -> dict[str, dict[str, Any]]:
    by_action: dict[int, list[dict[str, Any]]] = {action: [] for action in LEGAL_ACTIONS}
    for edge in graph.get("edges", {}).values():
        if str(edge.get("from_obs")) == str(obs):
            action = int(edge.get("act"))
            if action in by_action:
                by_action[action].append(edge)

    facts: dict[str, dict[str, Any]] = {}
    for action in LEGAL_ACTIONS:
        edges = by_action[action]
        if not edges:
            facts[str(action)] = {"known": False, "status": "UNKNOWN"}
            continue
        edge = max(edges, key=lambda item: int(item.get("count", 0)))
        status = "SAFE"
        if edge.get("terminal_zero"):
            status = "HOLE"
        elif str(edge.get("to_obs")) == str(obs):
            status = "SELF"
        facts[str(action)] = {
            "known": True,
            "to": edge.get("to_obs"),
            "count": int(edge.get("count", 0)),
            "status": status,
        }
    return facts


def _allowed_lines(rule_id: str, memory: dict[str, Any]) -> list[str]:
    if rule_id == "R1":
        return [f"R1 DONE OBS {memory['obs']} ACTIONS 0 1 2 3"]
    if rule_id == "R2":
        lines = []
        for action in LEGAL_ACTIONS:
            fact = memory["actions"][str(action)]
            status = fact["status"]
            if status == "UNKNOWN":
                lines.append(f"R2 DONE A {action} UNKNOWN")
            elif status == "SAFE":
                lines.append(f"R2 DONE A {action} SAFE COUNT {fact['count']} TO {fact['to']}")
            elif status == "HOLE":
                lines.append(f"R2 DENY A {action} HOLE")
            elif status == "SELF":
                lines.append(f"R2 DENY A {action} SELF")
        return lines
    if rule_id == "R3":
        unknown = _unknown_actions(memory["facts"])
        if memory["mode"] == "EXPLORE" and unknown:
            return [f"R3 DONE PICK {min(unknown)} UNKNOWN"]
        return ["R3 PASS NO_UNKNOWN"]
    if rule_id == "R4":
        picked = _picked_action(memory["facts"], "R3")
        if picked is not None:
            return [f"R4 DONE KEEP {picked}"]
        safe = _safe_action_counts(memory["facts"])
        if not safe:
            return ["R4 ERROR NO_SAFE_ACTION"]
        min_count = min(safe.values())
        best_action = min(action for action, count in safe.items() if count == min_count)
        return [f"R4 DONE PICK {best_action} LOW_COUNT_SAFE"]
    if rule_id == "R5":
        action = _picked_action(memory["facts"], "R4")
        if action is None:
            return ["R5 ERROR ILLEGAL_ACTION -1"]
        return [f"R5 DONE CHOOSE {action}"]
    return []


def _unknown_actions(facts: list[str]) -> list[int]:
    actions = []
    for line in facts:
        parts = line.split()
        if len(parts) == 5 and parts[:3] == ["R2", "DONE", "A"] and parts[4] == "UNKNOWN":
            actions.append(int(parts[3]))
    return actions


def _safe_action_counts(facts: list[str]) -> dict[int, int]:
    counts = {}
    for line in facts:
        parts = line.split()
        if len(parts) == 9 and parts[:3] == ["R2", "DONE", "A"] and parts[4] == "SAFE":
            counts[int(parts[3])] = int(parts[6])
    return counts


def _picked_action(facts: list[str], rule_id: str) -> int | None:
    for line in reversed(facts):
        parts = line.split()
        if len(parts) >= 4 and parts[0] == rule_id and parts[1] == "DONE" and parts[2] in {"PICK", "KEEP"}:
            return int(parts[3])
    return None
