from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from frozen_lake_ollama.agents import NonLlama1Agent, StepContext
from frozen_lake_ollama.memory import EnergyState, EventMemory


class NonLlama1AgentTests(unittest.TestCase):
    def test_agent_saves_graph_and_samples_legal_action(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            actions_log = []
            agent = NonLlama1Agent(actions_log=actions_log, graph_dir=Path(temp_dir), seed=10)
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
        self.assertEqual(len(graph_files), 1)
        self.assertEqual(actions_log[0]["agent"], "non_llama_1_graph")
        self.assertEqual(actions_log[1]["agent"], "non_llama_1")


if __name__ == "__main__":
    unittest.main()
