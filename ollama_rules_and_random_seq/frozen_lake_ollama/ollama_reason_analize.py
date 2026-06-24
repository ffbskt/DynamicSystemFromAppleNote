from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .json_utils import extract_json_object


ACTIONS = [0, 1, 2, 3]
UNKNOWN_ACTION_SCORE = 1_000_000.0


def action_scores_by_obs(
    graph: dict[str, Any],
    *,
    gamma: float = 0.9,
    exploration_weight: float = 0.05,
    terminal_zero_penalty: float = -10.0,
    iterations: int = 20,
) -> dict[str, dict[int, float]]:
    """Score actions from each observation using a small Q-learning-style utility.

    Missing actions are treated as unknown transitions and receive max score.
    Known actions combine reward closeness, propagated future value, and a
    visit penalty so overused transitions become less attractive.
    """
    observations = {str(node.get("obs")) for node in graph.get("nodes", {}).values()}
    outgoing = _outgoing_by_obs_action(graph)
    values = {obs: 0.0 for obs in observations}

    for _ in range(iterations):
        next_values = dict(values)
        for obs in observations:
            known_scores = [
                _known_edge_score(
                    edge,
                    values,
                    gamma=gamma,
                    exploration_weight=exploration_weight,
                    terminal_zero_penalty=terminal_zero_penalty,
                )
                for edge in outgoing.get(obs, {}).values()
            ]
            next_values[obs] = max(known_scores) if known_scores else 0.0
        values = next_values

    scores: dict[str, dict[int, float]] = {}
    for obs in observations:
        scores[obs] = {}
        for action in ACTIONS:
            edge = outgoing.get(obs, {}).get(action)
            if edge is None:
                scores[obs][action] = UNKNOWN_ACTION_SCORE
            else:
                scores[obs][action] = _known_edge_score(
                    edge,
                    values,
                    gamma=gamma,
                    exploration_weight=exploration_weight,
                    terminal_zero_penalty=terminal_zero_penalty,
                )
    return scores


def write_reason_analysis(
    *,
    actions_path: Path,
    graph_path: Path,
    output_path: Path,
) -> str:
    actions_data = json.loads(actions_path.read_text(encoding="utf-8"))
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    scores = action_scores_by_obs(graph)
    lines = compose_reason_analysis_text(actions_data, scores)
    text = "\n".join(lines) + ("\n" if lines else "")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return text


def compose_reason_analysis_text(actions_data: dict[str, Any], scores: dict[str, dict[int, float]]) -> list[str]:
    lines: list[str] = []
    for item in actions_data.get("actions", []):
        if item.get("kind") == "internal":
            continue
        prompt_payload = _prompt_payload(item)
        obs = prompt_payload.get("obs")
        step = prompt_payload.get("step")
        parsed = _parse_ollama_answer(item.get("ollama_answer", ""))
        if parsed is None:
            lines.append(f"step={step} obs={obs} action=INVALID score=NA best_action=NA best_score=NA")
            lines.append(f"INVALID_JSON: {item.get('ollama_answer', '')}")
            continue

        action = int(parsed["action"])
        obs_scores = scores.get(str(obs), {})
        chosen_score = obs_scores.get(action)
        best_action, best_score = _best_action(obs_scores)
        lines.append(
            "step={step} obs={obs} action={action} score={score} best_action={best_action} best_score={best_score}".format(
                step=step,
                obs=obs,
                action=action,
                score=_format_score(chosen_score),
                best_action=best_action if best_action is not None else "NA",
                best_score=_format_score(best_score),
            )
        )
        for reason in parsed.get("reasons_of_action", []):
            lines.append(str(reason))
    return lines


def _known_edge_score(
    edge: dict[str, Any],
    values: dict[str, float],
    *,
    gamma: float,
    exploration_weight: float,
    terminal_zero_penalty: float,
) -> float:
    if edge.get("terminal_zero"):
        return terminal_zero_penalty
    count = max(0, int(edge.get("count", 0)))
    reward = float(edge.get("best_rew", 0.0))
    future = values.get(str(edge.get("to_obs")), 0.0)
    visit_penalty = exploration_weight * math.sqrt(count)
    return reward + gamma * future - visit_penalty


def _outgoing_by_obs_action(graph: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    outgoing: dict[str, dict[int, dict[str, Any]]] = {}
    for edge in graph.get("edges", {}).values():
        obs = str(edge.get("from_obs"))
        action = int(edge.get("act"))
        outgoing.setdefault(obs, {})[action] = edge
    return outgoing


def _prompt_payload(action_item: dict[str, Any]) -> dict[str, Any]:
    try:
        prompt = action_item.get("prompt", [])
        return json.loads(prompt[1]["content"])
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        return {}


def _parse_ollama_answer(text: str) -> dict[str, Any] | None:
    try:
        parsed = extract_json_object(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if "action" not in parsed or "reasons_of_action" not in parsed:
        return None
    try:
        parsed["action"] = int(parsed["action"])
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed["reasons_of_action"], list):
        return None
    return parsed


def _best_action(obs_scores: dict[int, float]) -> tuple[int | None, float | None]:
    if not obs_scores:
        return None, None
    return max(obs_scores.items(), key=lambda item: item[1])


def _format_score(score: float | None) -> str:
    if score is None:
        return "NA"
    if score == UNKNOWN_ACTION_SCORE:
        return "MAX"
    return f"{score:.3f}"
