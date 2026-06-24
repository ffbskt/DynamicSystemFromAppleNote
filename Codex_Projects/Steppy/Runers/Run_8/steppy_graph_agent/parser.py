from __future__ import annotations

import json
import re
from typing import Any


class ParseError(ValueError):
    pass


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.I)
    if fenced:
        parsed = json.loads(fenced.group(1))
        if isinstance(parsed, dict):
            return parsed

    loose = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if loose:
        parsed = json.loads(loose.group(0))
        if isinstance(parsed, dict):
            return parsed

    raise ParseError("no JSON object found")


def parse_env_action(text: str, legal_actions: list[int]) -> dict[str, Any]:
    parsed = extract_json_object(text)
    if parsed.get("action_type") not in (None, "env_action"):
        raise ParseError("action_type is not env_action")
    try:
        action = int(parsed["action"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ParseError("missing or invalid action") from exc
    if action not in legal_actions:
        raise ParseError(f"illegal action: {action}")
    return {
        "action_type": "env_action",
        "action": action,
        "confidence": parsed.get("confidence"),
        "reason": parsed.get("reason", ""),
        "used_memory_node_ids": parsed.get("used_memory_node_ids", []),
        "raw": parsed,
    }


def parse_memory_command(text: str) -> dict[str, Any]:
    parsed = extract_json_object(text)
    if parsed.get("action_type") not in (None, "memory_action"):
        raise ParseError("action_type is not memory_action")
    operation = parsed.get("operation")
    selector = parsed.get("target_selector")
    if not isinstance(operation, str) or not operation:
        raise ParseError("missing memory operation")
    if not isinstance(selector, dict):
        raise ParseError("missing target_selector")
    return {
        "action_type": "memory_action",
        "operation": operation,
        "target_selector": selector,
        "intended_result": parsed.get("intended_result", ""),
        "reason": parsed.get("reason", ""),
        "expected_value": parsed.get("expected_value"),
        "raw": parsed,
    }


def parse_memory_patch(text: str) -> dict[str, Any]:
    parsed = extract_json_object(text)
    patch = parsed.get("memory_patch", parsed)
    if not isinstance(patch, dict):
        raise ParseError("memory_patch must be an object")
    patch.setdefault("create_nodes", [])
    patch.setdefault("create_edges", [])
    patch.setdefault("deprecate_nodes", [])
    if not isinstance(patch["create_nodes"], list):
        raise ParseError("create_nodes must be a list")
    if not isinstance(patch["create_edges"], list):
        raise ParseError("create_edges must be a list")
    if not isinstance(patch["deprecate_nodes"], list):
        raise ParseError("deprecate_nodes must be a list")
    return patch

