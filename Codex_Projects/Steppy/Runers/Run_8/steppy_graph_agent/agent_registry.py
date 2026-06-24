from __future__ import annotations

from collections.abc import Callable
from typing import Any


class AgentRegistry:
    def __init__(self) -> None:
        self.functions: dict[str, Callable[..., Any]] = {}
        self.visibility: dict[str, set[str]] = {}

    def register(self, name: str, function: Callable[..., Any]) -> None:
        self.functions[name] = function

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self.functions:
            raise KeyError(f"unknown function: {name}")
        return self.functions[name]

    def set_visibility(self, agent_name: str, node_types: set[str]) -> None:
        self.visibility[agent_name] = node_types

    def visible_types(self, agent_name: str) -> set[str]:
        return self.visibility.get(agent_name, set())

