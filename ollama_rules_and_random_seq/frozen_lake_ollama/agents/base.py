from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from frozen_lake_ollama.memory import EnergyState, EventMemory


@dataclass
class StepContext:
    memory: EventMemory
    energy: EnergyState
    game: int
    step: int
    observation: Any
    validation_error_count: int = 0


@dataclass
class AgentDecision:
    ok: bool
    validation_error_count: int
    action: int | None = None
    event_id: str | None = None
    reasons_of_action_len: int = 0
    error: str | None = None


class Agent(Protocol):
    def get_action(self, context: StepContext) -> AgentDecision:
        ...
