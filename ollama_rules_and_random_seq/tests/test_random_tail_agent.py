from __future__ import annotations

import json
import unittest
from typing import Any

from frozen_lake_ollama.agents import RandomTailAgent, StepContext
from frozen_lake_ollama.memory import EnergyState, EventMemory
from frozen_lake_ollama.ollama_client import OllamaResult


class RandomTailFakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> OllamaResult:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return OllamaResult(
            content=json.dumps({"actions": [0, 1, 2, 3] * 5}),
            elapsed_sec=0.0,
            raw={"done_reason": "stop", "eval_count": 1},
        )


class RandomTailAgentTests(unittest.TestCase):
    def test_generates_queue_and_returns_actions(self) -> None:
        client = RandomTailFakeClient()
        actions_log: list[dict[str, Any]] = []
        agent = RandomTailAgent(
            client=client,  # type: ignore[arg-type]
            actions_log=actions_log,
            timeout=3,
            seed=10,
        )

        decision = agent.get_action(
            StepContext(
                memory=EventMemory(),
                energy=EnergyState(total=9),
                game=1,
                step=0,
                observation=0,
            )
        )

        self.assertTrue(decision.ok)
        self.assertEqual(decision.action, 0)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(agent.queue[:3], [1, 2, 3])

    def test_novelty_saves_prefix_and_replays_it_next_episode(self) -> None:
        client = RandomTailFakeClient()
        agent = RandomTailAgent(
            client=client,  # type: ignore[arg-type]
            actions_log=[],
            timeout=3,
            seed=10,
        )
        memory = EventMemory()
        first = agent.get_action(
            StepContext(memory=memory, energy=EnergyState(total=9), game=1, step=0, observation=0)
        )
        memory.add_event(
            event_id=str(first.event_id),
            game=1,
            step=0,
            act=int(first.action),
            obs=4,
            rew=0.0,
            novelty_rew=5,
            done=False,
            important_memory_fragments_len=0,
            reasons_of_action_len=1,
        )

        second = agent.get_action(
            StepContext(memory=memory, energy=EnergyState(total=9), game=1, step=1, observation=4)
        )

        self.assertEqual(second.action, 1)
        self.assertEqual(len(agent.saved_sequences), 1)
        self.assertEqual(agent.saved_sequences[0]["sequence"], [0])
        self.assertEqual(agent.last_novelty_prefix, [0])

        third = agent.get_action(
            StepContext(memory=memory, energy=EnergyState(total=9), game=2, step=0, observation=0)
        )

        self.assertEqual(third.action, 0)
        self.assertEqual(len(client.calls), 2)


if __name__ == "__main__":
    unittest.main()
