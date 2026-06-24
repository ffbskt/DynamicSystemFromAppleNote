from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents import SimpleOllamaAgent, StepContext
from frozen_lake_ollama.memory import EnergyState, EventMemory
from frozen_lake_ollama.ollama_client import OllamaResult
from frozen_lake_ollama.resources import RagResource


class FakeClient:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> OllamaResult:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return OllamaResult(content=self.content, elapsed_sec=0.0, raw={"done_reason": "stop", "eval_count": 1})


class SimpleOllamaAgentTests(unittest.TestCase):
    def test_agent_returns_valid_action_and_logs_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            actions_log: list[dict[str, Any]] = []
            client = FakeClient('{"reasons_of_action":["try"],"action":2}')
            agent = SimpleOllamaAgent(
                client=client,  # type: ignore[arg-type]
                rag=RagResource(checkpoint_memory=None, graph_path=temp_path / "graph.json"),
                graph_images_dir=temp_path / "images",
                actions_log=actions_log,
                timeout=3,
                seed=10,
                num_predict=20,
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
        self.assertEqual(decision.action, 2)
        self.assertEqual(decision.reasons_of_action_len, 1)
        self.assertEqual(len(actions_log), 1)
        self.assertEqual(client.calls[0]["kwargs"]["seed"], 1010)


if __name__ == "__main__":
    unittest.main()
