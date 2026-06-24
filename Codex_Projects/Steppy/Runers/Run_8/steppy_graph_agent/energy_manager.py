from __future__ import annotations

from dataclasses import dataclass
from math import ceil


@dataclass
class EnergyState:
    energy: int = 100
    memory_size: int = 0
    step: int = 0


class EnergyManager:
    def __init__(self, *, memory_unit_letters: int = 40, memory_limit: int = 50) -> None:
        self.memory_unit_letters = memory_unit_letters
        self.memory_limit = memory_limit

    def compute_memory_size(self, active_memory_text: str) -> int:
        if not active_memory_text:
            return 0
        return ceil(len(active_memory_text) / self.memory_unit_letters)

    def update(
        self,
        state: EnergyState,
        *,
        action_kind: str,
        env_reward: float = 0.0,
        active_memory_text: str = "",
    ) -> EnergyState:
        action_cost = 1 if action_kind in {"env_action", "memory_action"} else 0
        memory_size = self.compute_memory_size(active_memory_text)
        overflow_cost = 1 if memory_size > self.memory_limit else 0
        reward_gain = int(env_reward)
        energy = max(0, min(100, state.energy - action_cost - overflow_cost + reward_gain))
        return EnergyState(energy=energy, memory_size=memory_size, step=state.step + 1)

