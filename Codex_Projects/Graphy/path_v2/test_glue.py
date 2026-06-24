from __future__ import annotations

from pathlib import Path
import unittest

import networkx as nx

from path_v2 import build_graph_space, count_glue_edges, flexible_search, glue_matches, memory_json_graph, path_pattern


class GlueTest(unittest.TestCase):
    def test_glue_creates_ea_and_mp_edges_for_one_path(self) -> None:
        memory = nx.DiGraph()
        rows = [
            ("a1", "1", "act"),
            ("obs", "0", "obs"),
            ("done", "False", "done"),
            ("a2", "2", "act"),
        ]
        for node, label, node_type in rows:
            memory.add_node(node, label=label, type=node_type)
        for (source, _, _), (target, _, _) in zip(rows, rows[1:]):
            memory.add_edge(source, target, type="N")
        pattern = path_pattern("1", "2")
        matches = flexible_search(memory, pattern)
        space, pattern_id = build_graph_space(memory, pattern)

        stats = glue_matches(space, pattern_id, matches)

        self.assertEqual(stats.ea_nodes, 1)
        self.assertEqual(stats.mp_edges, 4)
        self.assertEqual(stats.ea_edges, 5)
        self.assertEqual(count_glue_edges(space), stats)

    def test_multidigraph_keeps_parallel_mp_edges_for_overlapping_matches(self) -> None:
        memory = nx.DiGraph()
        rows = [
            ("a1", "1", "act"),
            ("m1", "0", "obs"),
            ("a2a", "2", "act"),
            ("m2", "0", "obs"),
            ("a2b", "2", "act"),
        ]
        for node, label, node_type in rows:
            memory.add_node(node, label=label, type=node_type)
        memory.add_edge("a1", "m1", type="N")
        memory.add_edge("m1", "a2a", type="N")
        memory.add_edge("a1", "m2", type="N")
        memory.add_edge("m2", "a2b", type="N")
        pattern = path_pattern("1", "2")
        matches = flexible_search(memory, pattern)
        space, pattern_id = build_graph_space(memory, pattern)

        glue_matches(space, pattern_id, matches)

        start_pattern = space.NC.pattern2nodes[pattern_id]["start"]
        mp_edges_from_a1 = [
            data["type"]
            for _, _, data in space.graph.edges("a1", data=True)
            if data.get("role") == "Mp" and data.get("type", "").startswith("Mp_")
        ]
        self.assertEqual(sorted(mp_edges_from_a1), ["Mp_0", "Mp_1"])

    def test_last_run_act1_x_act2_glue_counts(self) -> None:
        path = Path(__file__).resolve().parents[1] / "collorizing" / "last_run.json"
        memory = memory_json_graph(path)
        pattern = path_pattern("1", "2")
        matches = flexible_search(memory, pattern, max_length=20, max_window=100)
        space, pattern_id = build_graph_space(memory, pattern)

        stats = glue_matches(space, pattern_id, matches)

        self.assertEqual(stats.ea_nodes, 131)
        self.assertEqual(stats.mp_edges, 1475)
        self.assertEqual(stats.ea_edges, 1606)


if __name__ == "__main__":
    unittest.main()
