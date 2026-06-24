from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Readme_examples.examples.action_family_examples import (  # noqa: E402
    action_family_run_example,
    inserted_action_family_example,
    x_loop_family_example,
)


class ActionFamilyExamplesTest(unittest.TestCase):
    def test_x_loop_family_example_executes(self) -> None:
        result = x_loop_family_example(seed=2)

        self.assertEqual(len(result["x_graph"]["etr_nodes"]), 4)
        self.assertTrue(all(node["label"] == "$X" for node in result["x_graph"]["etr_nodes"]))
        self.assertTrue(result["edges"])

    def test_inserted_action_family_example_executes(self) -> None:
        result = inserted_action_family_example(seed=3)

        self.assertEqual(len(result["action_graph"].nodes), 4)
        self.assertTrue(set(result["actions"]).issubset({"0", "1", "2", "3"}))
        self.assertTrue(result["edges"])

    def test_action_family_run_example_uses_standard_memory_shape(self) -> None:
        result = action_family_run_example(seed=4, steps=4)
        memory_graph = result["memory_graph"]
        roles = [edge["role"] for edge in memory_graph.edges]

        self.assertEqual(result["summary"]["actions"], 4)
        self.assertEqual(result["summary"]["events"], 4)
        self.assertEqual(result["summary"]["node_count"], 16)
        self.assertIn("act_obs", roles)
        self.assertIn("obs_rew", roles)
        self.assertIn("rew_done", roles)
        self.assertNotIn("obs_done", roles)


if __name__ == "__main__":
    unittest.main()
