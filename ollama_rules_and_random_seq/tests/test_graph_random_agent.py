from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents import GraphRandomAgent, StepContext
from frozen_lake_ollama.memory import EnergyState, EventMemory
from frozen_lake_ollama.ollama_client import OllamaResult


class GraphFakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> OllamaResult:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        graph = {
            "nodes": [
                {"id": 0, "children": [{"id": 1, "weight": 1.0}]},
                {"id": 1, "children": [{"id": 2, "weight": 1.0}]},
                {"id": 2, "children": [{"id": 3, "weight": 1.0}]},
                {"id": 3, "children": [{"id": 0, "weight": 1.0}]},
            ]
        }
        return OllamaResult(content=json.dumps(graph), elapsed_sec=0.0, raw={"done_reason": "stop"})


class DuplicateInvalidGraphFakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> OllamaResult:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return OllamaResult(content='{"nodes":[]}', elapsed_sec=0.0, raw={"done_reason": "stop"})


class GraphRandomAgentTests(unittest.TestCase):
    def test_agent_saves_graph_and_returns_queued_action(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            client = GraphFakeClient()
            actions_log: list[dict[str, Any]] = []
            agent = GraphRandomAgent(
                client=client,  # type: ignore[arg-type]
                actions_log=actions_log,
                graph_dir=Path(temp_dir),
                timeout=3,
                seed=10,
                sequence_length=10,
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
            graph_files = list(Path(temp_dir).glob("*.json"))

        self.assertTrue(decision.ok)
        self.assertIn(decision.action, [0, 1, 2, 3])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(graph_files), 1)
        self.assertEqual(actions_log[0]["agent"], "graph_random_generator")
        self.assertTrue(actions_log[0]["valid"])
        self.assertEqual(actions_log[1]["agent"], "graph_random")
        self.assertEqual(len(agent.queue), 9)

    def test_agent_reuses_graph_when_context_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            client = GraphFakeClient()
            agent = GraphRandomAgent(
                client=client,  # type: ignore[arg-type]
                actions_log=[],
                graph_dir=Path(temp_dir),
                timeout=3,
                seed=10,
                sequence_length=1,
            )
            context = StepContext(memory=EventMemory(), energy=EnergyState(total=9), game=1, step=0, observation=0)
            first = agent.get_action(context)
            second = agent.get_action(context)

        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(len(client.calls), 1)

    def test_agent_regenerates_graph_when_context_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            client = GraphFakeClient()
            memory = EventMemory()
            agent = GraphRandomAgent(
                client=client,  # type: ignore[arg-type]
                actions_log=[],
                graph_dir=Path(temp_dir),
                timeout=3,
                seed=10,
                sequence_length=10,
            )
            first = agent.get_action(
                StepContext(memory=memory, energy=EnergyState(total=9), game=1, step=0, observation=0)
            )
            memory.count_novelty(4, done=False)
            second = agent.get_action(
                StepContext(memory=memory, energy=EnergyState(total=9), game=1, step=1, observation=4)
            )

        self.assertTrue(first.ok)
        self.assertTrue(second.ok)
        self.assertEqual(len(client.calls), 2)

    def test_agent_errors_on_duplicate_exact_graph_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            client = DuplicateInvalidGraphFakeClient()
            actions_log: list[dict[str, Any]] = []
            agent = GraphRandomAgent(
                client=client,  # type: ignore[arg-type]
                actions_log=actions_log,
                graph_dir=Path(temp_dir),
                timeout=3,
                seed=10,
            )
            decision = agent.get_action(
                StepContext(
                    memory=EventMemory(),
                    energy=EnergyState(total=9),
                    game=2,
                    step=0,
                    observation=0,
                )
            )

        self.assertFalse(decision.ok)
        self.assertIn("duplicate exact graph attempt", decision.error)
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(actions_log[-1]["duplicate"])


if __name__ == "__main__":
    unittest.main()
