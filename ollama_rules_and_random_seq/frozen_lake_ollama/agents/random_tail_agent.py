from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from frozen_lake_ollama.agents.base import AgentDecision, StepContext
from frozen_lake_ollama.json_utils import extract_json_object
from frozen_lake_ollama.memory import LEGAL_ACTIONS, readable_now
from frozen_lake_ollama.ollama_client import OllamaClient


RANDOM_TAIL_SYSTEM_PROMPT = (
    "Generate random FrozenLake actions. "
    "Return JSON only: {\"actions\":[0,1,2,3,...]}. "
    "Use only integers 0, 1, 2, 3."
)


@dataclass
class RandomTailAgent:
    client: OllamaClient
    actions_log: list[dict[str, Any]]
    timeout: int
    seed: int
    tail_length: int = 20
    num_predict: int = 120
    queue: list[int] = field(default_factory=list)
    executed_since_tail_start: list[int] = field(default_factory=list)
    saved_sequences: list[dict[str, Any]] = field(default_factory=list)
    last_novelty_prefix: list[int] = field(default_factory=list)
    last_novelty_event_id: str | None = None
    generation_count: int = 0
    last_seen_game: int | None = None

    def get_action(self, context: StepContext) -> AgentDecision:
        self._handle_new_episode(context)
        self._handle_previous_novelty(context)
        if not self.queue:
            self._rebuild_queue(context, reason="EMPTY_QUEUE")

        event_id = readable_now()
        action = self.queue.pop(0)
        self.executed_since_tail_start.append(action)
        self.actions_log.append(
            {
                "id": event_id,
                "agent": "random_tail",
                "prompt": [
                    {"role": "system", "content": "Use queued random-tail action."},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "obs": context.observation,
                                "step": context.step,
                                "queue_remaining": len(self.queue),
                                "last_novelty_prefix": self.last_novelty_prefix,
                                "saved_sequences_count": len(self.saved_sequences),
                            },
                            separators=(",", ":"),
                            sort_keys=True,
                        ),
                    },
                ],
                "ollama_answer": json.dumps(
                    {
                        "reasons_of_action": [f"RANDOM_TAIL action={action} queue_remaining={len(self.queue)}"],
                        "action": action,
                    },
                    separators=(",", ":"),
                ),
                "random_tail_queue_remaining": len(self.queue),
                "saved_sequences": list(self.saved_sequences),
            }
        )
        return AgentDecision(
            ok=True,
            event_id=event_id,
            action=action,
            reasons_of_action_len=1,
            validation_error_count=context.validation_error_count,
        )

    def _handle_previous_novelty(self, context: StepContext) -> None:
        if not context.memory.events:
            return
        previous = context.memory.events[-1]
        if "error" in previous:
            return
        if int(previous.get("novelty_rew", 0)) <= 0:
            return
        event_id = str(previous.get("id"))
        if event_id == self.last_novelty_event_id:
            return
        self.last_novelty_event_id = event_id
        self.saved_sequences.append(
            {
                "event_id": event_id,
                "obs": previous.get("obs"),
                "novelty_rew": int(previous.get("novelty_rew", 0)),
                "done": bool(previous.get("done", False)),
                "sequence": list(self.executed_since_tail_start),
            }
        )
        if not previous.get("done", False):
            self.last_novelty_prefix = list(self.executed_since_tail_start)

    def _handle_new_episode(self, context: StepContext) -> None:
        if self.last_seen_game is None:
            self.last_seen_game = context.game
            return
        if context.game == self.last_seen_game:
            return
        self.last_seen_game = context.game
        self.executed_since_tail_start = []
        self._rebuild_queue(context, reason="NEW_EPISODE")

    def _rebuild_queue(self, context: StepContext, *, reason: str) -> None:
        tail = self._generate_random_tail(context, reason=reason)
        self.queue = list(self.last_novelty_prefix) + tail

    def _generate_random_tail(self, context: StepContext, *, reason: str) -> list[int]:
        messages = [
            {"role": "system", "content": RANDOM_TAIL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "tail_length": self.tail_length,
                        "allowed_actions": LEGAL_ACTIONS,
                        "reason": reason,
                        "obs": context.observation,
                        "prefix": self.last_novelty_prefix,
                        "last_events": context.memory.last_events(5),
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            },
        ]
        result = self.client.chat(
            messages,
            timeout=self.timeout,
            temperature=1.0,
            seed=self.seed + context.game * 1000 + context.step * 100 + self.generation_count,
            num_predict=self.num_predict,
        )
        actions, error = _parse_actions(result.content, self.tail_length)
        repaired = False
        if actions is None:
            actions = _fallback_tail(self.seed + context.game * 1000 + context.step * 100 + self.generation_count, self.tail_length)
            repaired = True
        self.generation_count += 1
        self.actions_log.append(
            {
                "id": readable_now(),
                "kind": "internal",
                "agent": "random_tail_generator",
                "prompt": messages,
                "ollama_answer": result.content,
                "ollama_done_reason": result.raw.get("done_reason"),
                "ollama_eval_count": result.raw.get("eval_count"),
                "generated_actions": actions,
                "generation_reason": reason,
                "prefix": list(self.last_novelty_prefix),
                "error": error,
                "repaired": repaired,
            }
        )
        return actions


def _parse_actions(text: str, length: int) -> tuple[list[int] | None, str | None]:
    try:
        parsed = extract_json_object(text)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return None, f"Random tail output must be JSON. Details: {exc}"
    actions = parsed.get("actions")
    if not isinstance(actions, list):
        return None, "Random tail output missing actions list."
    result = []
    for item in actions[:length]:
        try:
            action = int(item)
        except (TypeError, ValueError):
            return None, "Random tail action must be integer."
        if action not in LEGAL_ACTIONS:
            return None, f"Random tail action {action} is illegal."
        result.append(action)
    if len(result) < length:
        return None, f"Random tail must contain at least {length} actions."
    return result, None


def _fallback_tail(seed: int, length: int) -> list[int]:
    # Tiny deterministic generator; avoids importing random just for fallback repair.
    value = seed & 0x7FFFFFFF
    actions = []
    for _ in range(length):
        value = (1103515245 * value + 12345) & 0x7FFFFFFF
        actions.append(value % 4)
    return actions
