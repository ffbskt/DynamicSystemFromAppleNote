from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from .json_utils import json_safe
from .memory import EnergyState


SYSTEM_PROMPT = (
    "You choose one action for non-slippery FrozenLake. "
    "Use the attached RAG graph image plus the small user JSON context. "
    "In the graph, edge label 'a1 c2' means action 1 was seen 2 times. "
    "Prefer low-count non-terminal actions that do not repeat the last pattern. "
    "Choose smaller-count actions to find new states. "
    "Avoid self-loops and terminal_zero actions when another action is available. "
    "Keep reasons_of_action to one short string under 40 words. "
    "Return compact JSON only: {\"reasons_of_action\":[\"short reason\"],\"action\":0}."
)


def build_action_messages(
    *,
    energy: EnergyState,
    game: int,
    step: int,
    observation: Any,
    rag_context: dict[str, Any],
    graph_image_path: Path | None = None,
    error_message: str | None = None,
) -> list[dict[str, Any]]:
    payload = {
        "game": game,
        "step": step,
        "obs": json_safe(observation),
        "total_energy": energy.total,
        "rag": json_safe(rag_context),
        "error_message": error_message,
    }
    if error_message is not None:
        payload["correct_answer_example"] = {
            "reasons_of_action": ["short reason"],
            "action": "insert one integer: 0, 1, 2, or 3",
        }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        _user_message(payload, graph_image_path),
    ]


def _user_message(payload: dict[str, Any], graph_image_path: Path | None) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "user",
        "content": json.dumps(json_safe(payload), separators=(",", ":"), sort_keys=True),
    }
    if graph_image_path is not None:
        message["images"] = [base64.b64encode(graph_image_path.read_bytes()).decode("ascii")]
    return message
