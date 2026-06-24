from __future__ import annotations

import json
import unittest

from steppy_graph_agent.graph_storage import GraphStorage
from steppy_graph_agent.prompt_builder import PromptBuilder
from steppy_graph_agent.retriever import Retriever
from steppy_graph_agent.scheduler import Scheduler


class RetrieverPromptSchedulerTest(unittest.TestCase):
    def test_retriever_recent_and_active_memory(self) -> None:
        storage = GraphStorage()
        storage.add_node(type="step", label="1", index=1)
        storage.add_node(type="step", label="2", index=2)
        storage.add_node(type="memory_item", label="low", body="low", active=True, score=0)
        storage.add_node(type="memory_item", label="high", body="high", active=True, score=5)

        retriever = Retriever(storage)
        self.assertEqual(retriever.recent_steps(1)[0]["index"], 2)
        self.assertEqual(retriever.active_memory(1)[0]["label"], "high")

    def test_prompt_builder_contains_schema_and_energy(self) -> None:
        prompt = PromptBuilder().rl_action({"energy": 42, "legal_actions": [0, 1, 2, 3]})
        parsed = json.loads(prompt)
        self.assertEqual(parsed["state"]["energy"], 42)
        self.assertEqual(parsed["return_json_only_with_schema"]["action_type"], "env_action")

    def test_scheduler(self) -> None:
        scheduler = Scheduler()
        self.assertEqual(scheduler.choose_branch(energy=0, memory_size=0, last_reward=0), "stop")
        self.assertEqual(scheduler.choose_branch(energy=10, memory_size=51, last_reward=0), "memory_action_path")
        self.assertEqual(scheduler.choose_branch(energy=10, memory_size=10, last_reward=0), "env_action_path")


if __name__ == "__main__":
    unittest.main()

