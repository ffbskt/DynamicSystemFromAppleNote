from __future__ import annotations

import unittest

from run import ActionGraph, MemoryGraph, add_next_action, add_next_event, env_step, get_next_action, run_steps


class Run2ActMemTests(unittest.TestCase):
    def test_deterministic_action_cycle_and_memory_shape(self) -> None:
        action_graph = ActionGraph.deterministic_cycle([0, 1, 2, 3])
        memory_graph = MemoryGraph()
        actions = []

        for _ in range(4):
            action = get_next_action(action_graph)
            actions.append(int(action["label"]))
            memory_action = add_next_action(memory_graph, action)
            output = env_step(memory_graph)
            event = add_next_event(memory_graph, output)
            self.assertEqual(memory_graph.edges[-3]["from"], memory_action["id"])
            self.assertEqual(memory_graph.edges[-3]["to"], event["obs"]["id"])
            self.assertEqual(memory_graph.edges[-2]["from"], event["obs"]["id"])
            self.assertEqual(memory_graph.edges[-2]["to"], event["rew"]["id"])
            self.assertEqual(memory_graph.edges[-1]["from"], event["obs"]["id"])
            self.assertEqual(memory_graph.edges[-1]["to"], event["done"]["id"])

        self.assertEqual(actions, [0, 1, 2, 3])
        self.assertEqual(memory_graph.summary()["events"], 4)
        self.assertEqual(memory_graph.summary()["action_counts"], {"0": 1, "1": 1, "2": 1, "3": 1})

    def test_smoke_1000_steps(self) -> None:
        _action_graph, memory_graph, elapsed = run_steps(steps=1000, seed=3)
        summary = memory_graph.summary()
        self.assertEqual(summary["events"], 1000)
        self.assertGreater(summary["open_state_count"], 0)
        self.assertGreater(summary["node_count"], 0)
        self.assertGreater(elapsed, 0.0)


if __name__ == "__main__":
    unittest.main()

