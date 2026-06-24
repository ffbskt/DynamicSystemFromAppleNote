from __future__ import annotations

import json
import unittest

from frozen_lake_ollama.memory import EnergyState
from frozen_lake_ollama.prompts import build_action_messages


class PromptTests(unittest.TestCase):
    def test_prompt_contains_only_rag_context_and_error(self) -> None:
        rag_context = {
            "graph_image_explanation": "edge label 'a1 c2' means action 1 seen 2 times",
            "current_obs": 4,
            "last_5_sequence": [{"obs": 0, "act": 1, "next_obs": 4, "rew": 0.0}],
            "untried_actions": [0, 2, 3],
        }
        messages = build_action_messages(
            energy=EnergyState(total=8),
            game=1,
            step=2,
            observation=4,
            rag_context=rag_context,
            error_message="bad json",
        )
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["rag"], rag_context)
        self.assertEqual(payload["error_message"], "bad json")
        self.assertIn("correct_answer_example", payload)
        self.assertNotIn("history", payload)
        self.assertNotIn("open_states", payload)
        self.assertNotIn("novelty_rew", payload)
        self.assertNotIn("important_memory_fragments", json.dumps(payload))
        self.assertNotIn("full_graph_triplets", json.dumps(payload))
        self.assertIn("insert", payload["correct_answer_example"]["action"])

    def test_system_prompt_has_exact_json_shape(self) -> None:
        messages = build_action_messages(
            energy=EnergyState(total=5),
            game=1,
            step=0,
            observation=0,
            rag_context={"current_obs": 0, "last_5_sequence": [], "untried_actions": [0, 1, 2, 3]},
        )
        self.assertIn('"reasons_of_action"', messages[0]["content"])
        self.assertIn('"action"', messages[0]["content"])
        self.assertIn("attached RAG graph image", messages[0]["content"])
        self.assertIn("a1 c2", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
