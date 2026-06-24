from __future__ import annotations

from typing import Any, Protocol


class EnvProtocol(Protocol):
    action_space: Any

    def reset(self) -> Any:
        ...

    def step(self, action: int) -> Any:
        ...


class EnvAdapter:
    def __init__(self, env: EnvProtocol, legal_actions: list[int] | None = None) -> None:
        self.env = env
        self._legal_actions = legal_actions

    def legal_actions(self) -> list[int]:
        if self._legal_actions is not None:
            return list(self._legal_actions)
        n = getattr(getattr(self.env, "action_space", None), "n", None)
        if n is None:
            raise ValueError("cannot infer legal actions")
        return list(range(int(n)))

    def reset(self) -> dict[str, Any]:
        result = self.env.reset()
        if isinstance(result, tuple):
            observation, info = result
        else:
            observation, info = result, {}
        return {"observation": observation, "info": info}

    def step(self, action: int) -> dict[str, Any]:
        result = self.env.step(action)
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
            done = bool(terminated or truncated)
        else:
            observation, reward, done, info = result
        return {"observation": observation, "reward": float(reward), "done": bool(done), "info": info}


class CounterEnv:
    """Tiny deterministic env for tests and offline demos."""

    def __init__(self) -> None:
        self.state = 0
        self.action_space = type("ActionSpace", (), {"n": 4})()

    def reset(self) -> tuple[int, dict[str, Any]]:
        self.state = 0
        return self.state, {}

    def step(self, action: int) -> tuple[int, float, bool, dict[str, Any]]:
        self.state += int(action)
        reward = 1.0 if self.state >= 3 else 0.0
        done = self.state >= 3
        return self.state, reward, done, {}

