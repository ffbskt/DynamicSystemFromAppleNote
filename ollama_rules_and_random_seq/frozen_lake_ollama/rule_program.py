from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .json_utils import extract_json_object
from .memory import LEGAL_ACTIONS


DEFAULT_RULE_CONTEXT_PATH = Path(__file__).resolve().parent / "rule_contexts" / "minimal_rules.json"
VALID_STATUSES = {"DONE", "PASS", "DENY", "ERROR"}


def load_rule_context(path: Path = DEFAULT_RULE_CONTEXT_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_rule_context(context: dict[str, Any]) -> None:
    if not isinstance(context.get("rules"), list) or not context["rules"]:
        raise ValueError("Rule context must contain non-empty rules list.")
    if context.get("allowed_actions") != LEGAL_ACTIONS:
        raise ValueError(f"Rule context allowed_actions must be {LEGAL_ACTIONS}.")
    seen_ids: set[str] = set()
    for index, rule in enumerate(context["rules"], start=1):
        expected_id = f"R{index}"
        rule_id = rule.get("id")
        if rule_id != expected_id:
            raise ValueError(f"Rule id must be sequential. Expected {expected_id}, got {rule_id}.")
        if rule_id in seen_ids:
            raise ValueError(f"Duplicate rule id: {rule_id}.")
        seen_ids.add(rule_id)
        if not rule.get("task") or not isinstance(rule.get("output"), list):
            raise ValueError(f"Rule {rule_id} must have task and output list.")


def split_rule_blocks(context: dict[str, Any]) -> list[dict[str, Any]]:
    validate_rule_context(context)
    return list(context["rules"])


def parse_rule_lines(text: str, rule_id: str) -> tuple[list[str] | None, str | None]:
    try:
        parsed = extract_json_object(text)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return None, f"Rule output must be one JSON object. Details: {exc}"
    raw_lines = parsed.get("lines")
    if raw_lines is None and "line" in parsed:
        raw_lines = [parsed["line"]]
    if not isinstance(raw_lines, list) or not raw_lines:
        return None, "Rule output must contain non-empty 'lines' list."
    lines = []
    for raw_line in raw_lines:
        if not isinstance(raw_line, str):
            return None, "Each rule line must be a string."
        parts = raw_line.split()
        if len(parts) < 2:
            return None, "Rule line is too short."
        if parts[0] != rule_id:
            return None, f"Rule line must start with {rule_id}."
        if parts[1] not in VALID_STATUSES:
            return None, f"Rule status must be one of {sorted(VALID_STATUSES)}."
        lines.append(raw_line)
    return lines, None


def parse_rule_line(text: str, rule_id: str) -> tuple[str | None, str | None]:
    lines, error = parse_rule_lines(text, rule_id)
    if lines is None:
        return None, error
    if len(lines) != 1:
        return None, "Rule output must contain exactly one line."
    return lines[0], None


def parse_final_decision(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = extract_json_object(text)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return None, f"Final output must be one JSON object. Details: {exc}"
    if "action" not in parsed:
        return None, "Final output missing action."
    try:
        action = int(parsed["action"])
    except (TypeError, ValueError):
        return None, "Final action must be an integer."
    if action not in LEGAL_ACTIONS:
        return None, f"Final action {action} is illegal."
    trace = parsed.get("trace", [])
    if not isinstance(trace, list):
        return None, "Final trace must be a list."
    parsed["action"] = action
    parsed["trace"] = [str(item) for item in trace]
    return parsed, None


def chosen_action_from_trace(trace: list[str]) -> int | None:
    for line in reversed(trace):
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "R5" and parts[1] == "DONE" and parts[2] == "CHOOSE":
            try:
                action = int(parts[3])
            except ValueError:
                return None
            return action if action in LEGAL_ACTIONS else None
    return None
