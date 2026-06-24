from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass, field
from typing import Any


LEGAL_ACTIONS = [0, 1, 2, 3]


def readable_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass
class EnergyState:
    total: int = 60
    action_cost: int = 1
    invalid_json_cost: int = 2
    reward_gain: int = 25
    novelty_gain: int = 5
    max_total: int = 100

    def spend_action(self) -> None:
        self.total = max(0, self.total - self.action_cost)

    def spend_invalid_json(self, fine: int | None = None) -> None:
        cost = self.invalid_json_cost if fine is None else fine
        self.total = max(0, self.total - cost)

    def recover_reward(self, reward: float) -> None:
        if reward > 0:
            self.total = min(self.max_total, self.total + self.reward_gain)

    def recover_novelty(self, novelty_rew: int) -> None:
        if novelty_rew > 0:
            self.total = min(self.max_total, self.total + novelty_rew)


@dataclass
class EventMemory:
    events: list[dict[str, Any]] = field(default_factory=list)
    seen_observations: set[str] = field(default_factory=set)
    open_states: set[str] = field(default_factory=set)
    novelty_rew: int = 0

    def last_events(self, limit: int) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return self.events[-limit:]

    def add_event(
        self,
        *,
        event_id: str,
        game: int,
        step: int,
        act: int,
        obs: Any,
        rew: float,
        done: bool,
        novelty_rew: int,
        important_memory_fragments_len: int,
        reasons_of_action_len: int,
        energy_after: int | None = None,
    ) -> dict[str, Any]:
        event = {
            "id": event_id,
            "n_game": int(game),
            "n_step": int(step),
            "act": int(act),
            "obs": obs,
            "rew": float(rew),
            "novelty_rew": int(novelty_rew),
            "done": bool(done),
            "important_memory_fragments_len": int(important_memory_fragments_len),
            "reasons_of_action_len": int(reasons_of_action_len),
        }
        if energy_after is not None:
            event["energy_after"] = int(energy_after)
        self.events.append(event)
        return event

    def count_novelty(self, obs: Any, done: bool, novelty_gain: int = 5) -> int:
        obs_key = str(obs)
        if not done:
            self.open_states.add(obs_key)
        if obs_key in self.seen_observations:
            return 0
        self.seen_observations.add(obs_key)
        self.novelty_rew += novelty_gain
        return novelty_gain

    def add_validation_error(
        self,
        *,
        event_id: str,
        game: int,
        step: int,
        error: str,
        validation_error_number: int,
        fine: int,
        energy_after: int,
    ) -> dict[str, Any]:
        event = {
            "id": event_id,
            "n_game": int(game),
            "n_step": int(step),
            "error": error,
            "validation_error_number": int(validation_error_number),
            "fine": int(fine),
            "energy_after": int(energy_after),
        }
        self.events.append(event)
        return event

    def to_json(self, energy: EnergyState) -> dict[str, Any]:
        return {
            "total_energy": energy.total,
            "open_states": sorted(self.open_states, key=str),
            "novelty_rew": self.novelty_rew,
            "events": self.events,
        }
