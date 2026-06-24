from __future__ import annotations

from typing import Any

from .json_utils import extract_json_object
from .memory import LEGAL_ACTIONS


REQUIRED_KEYS = ("reasons_of_action", "action")


def validate_action_response(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = extract_json_object(text)
    except (ValueError, TypeError) as exc:
        return None, f"Validator error: response must contain one JSON object. Details: {exc}"

    missing = [key for key in REQUIRED_KEYS if key not in parsed]
    if missing:
        return None, f"Validator error: missing keys {missing}. Required keys are {list(REQUIRED_KEYS)}."

    try:
        action = int(parsed["action"])
    except (TypeError, ValueError):
        return None, "Validator error: action must be an integer from [0, 1, 2, 3]."

    if action not in LEGAL_ACTIONS:
        return None, f"Validator error: action {action} is illegal. Use one of {LEGAL_ACTIONS}."

    if not isinstance(parsed["reasons_of_action"], list):
        return None, "Validator error: reasons_of_action must be a list."

    parsed["action"] = action
    return parsed, None
