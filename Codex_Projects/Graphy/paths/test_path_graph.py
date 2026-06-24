from __future__ import annotations

import json
import unittest
from pathlib import Path

from paths import build_memory_family, build_sequence_family, expand_path, expand_path_dfs, family_stats, loop_stats
from paths.demo_composition import build_explicit_composition_graph, build_middle_composition_graph
from paths.demo_loop_family import build_loop_family_graph
from paths.path_graph import down_path


class SimplePathGraphTest(unittest.TestCase):
    def test_random_expand_path_returns_ten_target_paths(self) -> None:
        graph = build_loop_family_graph()
        paths = expand_path(graph, runs=10, max_length=10, seed=7)

        self.assertEqual(len(paths), 10)
        self.assertTrue(all(item["path"][0] == "a1" for item in paths))
        self.assertTrue(all(item["path"][-1] in {"a3", "a4"} for item in paths))

    def test_dfs_expand_path_finds_all_paths_under_limit(self) -> None:
        graph = build_loop_family_graph()
        paths = expand_path_dfs(graph, max_length=4)

        self.assertGreater(len(paths), 0)
        self.assertTrue(all(item["path"][0] == "a1" for item in paths))
        self.assertTrue(all(item["path"][-1] in {"a3", "a4"} for item in paths))
        self.assertTrue(all(0 < item["probability"] <= 1 for item in paths))
        self.assertLessEqual(sum(item["probability"] for item in paths), 1.0)

    def test_explicit_composition_crosses_a2_a3_once(self) -> None:
        graph = build_explicit_composition_graph()
        paths = expand_path_dfs(graph, max_length=7)

        self.assertGreater(len(paths), 0)
        for item in paths:
            pairs = list(zip(item["path"], item["path"][1:]))
            self.assertEqual(pairs.count(("a2", "a3")), 1)
            self.assertFalse(any(source in {"a3", "a4"} and target in {"a1", "a2"} for source, target in pairs))

    def test_down_path_lowers_middle_ea_edge_to_all_cross_edges(self) -> None:
        graph = down_path(build_middle_composition_graph())
        lowered = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("type") == "En" and data.get("lowered_from") == "En_Ea12_Ea34"
        ]
        lowered_pairs = {
            (
                next(source for source, _, data in graph.in_edges(edge_node, data=True) if data.get("type") == "N"),
                next(target for _, target, data in graph.out_edges(edge_node, data=True) if graph.nodes[target].get("type") == "act"),
            )
            for edge_node in lowered
        }

        self.assertEqual(lowered_pairs, {("a1", "a3"), ("a1", "a4"), ("a2", "a3"), ("a2", "a4")})
        self.assertEqual(sum(1 for node in graph.successors("En_Ea12_Ea34_a1_a3") if graph.nodes[node].get("type") == "count"), 1)

    def test_memory_global_policy_merges_repeated_labels(self) -> None:
        nodes, edges = _memory_json()
        graph = build_memory_family(nodes, edges, limit=100, policy="global_merge")
        stats = family_stats(graph)

        self.assertLess(stats["node_types"]["act"], 25)
        self.assertLess(stats["node_types"]["obs"], 25)
        self.assertIn("inf", stats["count_labels"])
        self.assertEqual(stats["en_missing_count"], 0)

    def test_memory_context_policy_preserves_single_exact_main_line(self) -> None:
        nodes, edges = _memory_json()
        graph = build_memory_family(nodes, edges, limit=100, policy="context_subpath")
        paths = expand_path_dfs(graph, max_length=120)
        stats = family_stats(graph)

        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0]["path"][0], nodes[0]["id"])
        self.assertEqual(paths[0]["path"][-1], nodes[99]["id"])
        self.assertIn("inf", stats["count_labels"])
        self.assertGreater(len(stats["loops"]), 0)
        self.assertGreater(stats["node_types"]["$Ea"], 1)
        self.assertEqual(stats["en_missing_count"], 0)

    def test_context_policy_adds_reusable_loop_eas_for_repeated_runs(self) -> None:
        graph = build_sequence_family(["1", "1", "1", "3", "2", "2", "1", "1"])
        paths = expand_path_dfs(graph, max_length=20)
        loops = [loop for loop in loop_stats(graph) if loop["loop_kind"] == "run"]

        self.assertEqual(len(paths), 1)
        self.assertEqual([graph.nodes[node]["memory_label"] for node in paths[0]["path"]], ["1", "1", "1", "3", "2", "2", "1", "1"])
        self.assertEqual(
            [(loop["body"], loop["count"], loop["members"]) for loop in loops],
            [("node:1->node:1", "2", 3), ("node:2->node:2", "1", 2), ("node:1->node:1", "1", 2)],
        )


def _memory_json() -> tuple[list[dict], list[dict]]:
    data = json.loads((Path(__file__).resolve().parents[1] / "collorizing" / "last_run.json").read_text(encoding="utf-8"))
    return data["memory_graph"]["nodes"], data["memory_graph"]["edges"]


if __name__ == "__main__":
    unittest.main()
