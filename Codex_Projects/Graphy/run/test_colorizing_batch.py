from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))

from colorizing_batch import (
    batch_summary_table,
    edge_label_list,
    generate_x_loop_graph,
    insert_actions,
    run_action_graph,
    run_batch,
)


class ColorizingBatchTests(unittest.TestCase):
    def test_generate_x_loop_graph_has_three_to_five_nodes_and_cycle(self) -> None:
        graph = generate_x_loop_graph(random.Random(2))

        self.assertGreaterEqual(len(graph["nodes"]), 3)
        self.assertLessEqual(len(graph["nodes"]), 5)
        self.assertTrue(all(node["label"] == "$X" for node in graph["nodes"]))
        cycle_edges = [edge for edge in graph["edges"] if edge["role"] == "cycle"]
        self.assertEqual(len(cycle_edges), len(graph["nodes"]))

    def test_insert_actions_replaces_all_x_nodes_with_action_options(self) -> None:
        x_graph = generate_x_loop_graph(random.Random(3))
        action_graph = insert_actions(x_graph, random.Random(4))

        self.assertEqual(len(action_graph.nodes), len(x_graph["nodes"]))
        self.assertTrue(all(node["type"] == "act_option" for node in action_graph.nodes))
        self.assertTrue(all(node["label"] in {"0", "1", "2", "3"} for node in action_graph.nodes))
        self.assertEqual(len(action_graph.edges), len(x_graph["edges"]))
        self.assertTrue(edge_label_list(action_graph.to_dict()))

    def test_run_action_graph_uses_standard_memory_shape(self) -> None:
        x_graph = generate_x_loop_graph(random.Random(5), min_nodes=3, max_nodes=3)
        action_graph = insert_actions(x_graph, random.Random(6))

        memory_graph, _elapsed = run_action_graph(action_graph, steps=2)

        roles = [edge["role"] for edge in memory_graph.edges]
        self.assertIn("act_obs", roles)
        self.assertIn("obs_rew", roles)
        self.assertIn("rew_done", roles)
        self.assertIn("next_action", roles)
        self.assertNotIn("obs_done", roles)

        nodes = {node["id"]: node for node in memory_graph.nodes}
        for edge in memory_graph.edges:
            if edge["role"] == "next_action":
                self.assertEqual(nodes[edge["from"]]["type"], "obs")
                self.assertEqual(nodes[edge["to"]]["type"], "act")
            if edge["role"] == "rew_done":
                self.assertEqual(nodes[edge["from"]]["type"], "rew")
                self.assertEqual(nodes[edge["to"]]["type"], "done")

    def test_run_batch_writes_manifest_and_json_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            results = run_batch(count=3, steps=2, seed=7, output_dir=Path(tmpdir))

            self.assertEqual(len(results), 3)
            self.assertTrue((Path(tmpdir) / "manifest.json").exists())
            for index in range(3):
                self.assertTrue((Path(tmpdir) / f"run_{index:02d}.json").exists())

    def test_batch_summary_table_has_expected_columns_and_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_batch(count=2, steps=3, seed=8, output_dir=Path(tmpdir))

            rows = batch_summary_table(Path(tmpdir))

            self.assertEqual(len(rows), 2)
            self.assertEqual(
                set(rows[0]),
                {
                    "Run",
                    "Act graph N/E",
                    "Actions in graph",
                    "Game action counts",
                    "Steps",
                    "New obs (# / ids)",
                },
            )
            self.assertEqual(rows[0]["Run"], "run_00")
            self.assertEqual(rows[0]["Steps"], 3)
            self.assertIn("/", rows[0]["Act graph N/E"])
            self.assertIn("/", rows[0]["New obs (# / ids)"])
            self.assertTrue(any(name in rows[0]["Game action counts"] for name in {"L", "Down", "R", "U"}))


if __name__ == "__main__":
    unittest.main()
