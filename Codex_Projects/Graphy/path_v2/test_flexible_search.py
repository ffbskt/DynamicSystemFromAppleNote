from __future__ import annotations

from pathlib import Path
import unittest

import networkx as nx

from path_v2 import flexible_search, memory_json_graph, path_pattern


def graph_from_rows(rows: list[tuple[str, str, str]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for node_id, label, node_type in rows:
        graph.add_node(node_id, label=label, type=node_type)
    for (source, _, _), (target, _, _) in zip(rows, rows[1:]):
        graph.add_edge(source, target, type="N")
    return graph


def direct_en_pattern(start_label: str, end_label: str, max_num: str = "all") -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("start", label=start_label, type="node")
    pattern.add_node("edge", label="En", type="En")
    pattern.add_node("end", label=end_label, type="node")
    pattern.add_node("max", label=max_num, type="max_num")
    pattern.add_edge("start", "edge", type="N")
    pattern.add_edge("edge", "end", type="N")
    pattern.add_edge("edge", "max", type="N")
    return pattern


class FlexibleSearchTest(unittest.TestCase):
    def test_direct_en_all_matches_all_child_targets(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a1", label="a1", type="node")
        for node in ["a2", "a2p", "a2pp"]:
            graph.add_node(node, label="a2", type="node")
            graph.add_edge("a1", node, type="N")

        matches = flexible_search(graph, direct_en_pattern("a1", "a2", "all"))

        self.assertEqual([match.path for match in matches], [("a1", "a2"), ("a1", "a2p"), ("a1", "a2pp")])

    def test_direct_en_max_num_two_keeps_first_two_child_targets(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a1", label="a1", type="node")
        for node in ["a2", "a2p", "a2pp"]:
            graph.add_node(node, label="a2", type="node")
            graph.add_edge("a1", node, type="N")

        matches = flexible_search(graph, direct_en_pattern("a1", "a2", "2"))

        self.assertEqual([match.path for match in matches], [("a1", "a2"), ("a1", "a2p")])

    def test_direct_en_max_num_zero_matches_no_child_targets(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a1", label="a1", type="node")
        graph.add_node("a2", label="a2", type="node")
        graph.add_edge("a1", "a2", type="N")

        self.assertEqual(flexible_search(graph, direct_en_pattern("a1", "a2", "0")), [])

    def test_direct_exit_beats_side_detour(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("m", label="m", type="node")
        graph.add_node("b", label="b", type="node")
        graph.add_edge("a", "b", type="N")
        graph.add_edge("a", "m", type="N")
        graph.add_edge("m", "b", type="N")

        matches = flexible_search(graph, path_pattern("a", "b", start_type="node", end_type="node"))

        self.assertEqual([match.path for match in matches], [("a", "b")])

    def test_x_loop_matches_until_end_action(self) -> None:
        graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("obs0", "0", "obs"),
                ("done0", "False", "done"),
                ("a3", "3", "act"),
                ("obs1", "0", "obs"),
                ("done1", "False", "done"),
                ("a2", "2", "act"),
            ]
        )

        matches = flexible_search(graph, path_pattern("1", "2"))

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].path, ("a1", "obs0", "done0", "a3", "obs1", "done1", "a2"))
        self.assertEqual(matches[0].mapping["x"], ("obs0", "done0", "a3", "obs1", "done1"))

    def test_loop_false_records_revisit_mistake(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("m", label="m", type="node")
        graph.add_edge("a", "m", type="N")
        graph.add_edge("m", "a", type="N")
        pattern = path_pattern("a", "a", start_type="node", end_type="node")
        pattern.remove_edge("x", "x")
        pattern.add_node("loop_edge", label="En", type="En")
        pattern.add_node("loop_false", label="False", type="loop")
        pattern.add_edge("x", "loop_edge", type="N")
        pattern.add_edge("loop_edge", "x", type="N")
        pattern.add_edge("loop_edge", "loop_false", type="N")

        matches = flexible_search(graph, pattern, max_length=5)

        self.assertEqual(matches[0].path, ("a", "m", "a"))
        self.assertEqual(matches[0].mistakes, (("edge", "m", "a", "loop_false"),))
        self.assertLess(matches[0].score, 1.0)

    def test_early_end_candidate_can_remain_inside_x_if_rest_of_pattern_fails(self) -> None:
        graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("mid0", "0", "obs"),
                ("early_a2", "2", "act"),
                ("mid1", "3", "obs"),
                ("late_a2", "2", "act"),
                ("b2", "b2", "node"),
            ]
        )
        pattern = path_pattern("1", "2")
        pattern.add_node("b2", label="b2", type="node")
        pattern.add_edge("end", "b2", type="N")

        matches = flexible_search(graph, pattern)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].mapping["end"], "late_a2")
        self.assertEqual(matches[0].mapping["x"], ("mid0", "early_a2", "mid1"))

    def test_en_count_node_bounds_x_loop(self) -> None:
        pattern = path_pattern("1", "2")
        pattern.remove_edge("x", "x")
        pattern.add_node("loop_edge", label="En", type="En")
        pattern.add_node("limit", label="<3", type="$N")
        pattern.add_edge("x", "loop_edge", type="N")
        pattern.add_edge("loop_edge", "x", type="N")
        pattern.add_edge("loop_edge", "limit", type="N")

        ok_graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("m0", "0", "obs"),
                ("m1", "1", "obs"),
                ("m2", "3", "act"),
                ("a2", "2", "act"),
            ]
        )
        too_long_graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("m0", "0", "obs"),
                ("m1", "1", "obs"),
                ("m2", "3", "act"),
                ("m3", "0", "obs"),
                ("a2", "2", "act"),
            ]
        )

        self.assertEqual(len(flexible_search(ok_graph, pattern)), 1)
        self.assertEqual(flexible_search(too_long_graph, pattern), [])

    def test_en_all_children_links_takes_whole_outgoing_layer(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("b", label="b", type="node")
        graph.add_node("m", label="m", type="node")
        graph.add_node("c", label="c", type="node")
        graph.add_edge("a", "b", type="N")
        graph.add_edge("a", "m", type="N")
        graph.add_edge("b", "c", type="N")
        graph.add_edge("m", "c", type="N")
        pattern = path_pattern("a", "c", start_type="node", end_type="node")
        pattern.remove_edge("x", "x")
        pattern.add_node("layer", label="all children links", type="En")
        pattern.add_edge("x", "layer", type="N")
        pattern.add_edge("layer", "x", type="N")

        matches = flexible_search(graph, pattern)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].mapping["x"], ("b", "m"))
        self.assertEqual(matches[0].path, ("a", "b", "m", "c"))

    def test_en_all_children_links_can_take_four_outgoing_edges(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("c", label="c", type="node")
        for label in ["b", "m", "n", "q"]:
            graph.add_node(label, label=label, type="node")
            graph.add_edge("a", label, type="N")
            graph.add_edge(label, "c", type="N")
        pattern = path_pattern("a", "c", start_type="node", end_type="node")
        pattern.remove_edge("x", "x")
        pattern.add_node("layer", label="all children links", type="En")
        pattern.add_edge("x", "layer", type="N")
        pattern.add_edge("layer", "x", type="N")

        matches = flexible_search(graph, pattern)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].mapping["x"], ("b", "m", "n", "q"))

    def test_first_100_last_run_nodes_find_act1_to_act2_paths(self) -> None:
        path = Path(__file__).resolve().parents[1] / "collorizing" / "last_run.json"
        graph = memory_json_graph(path, limit=100)

        matches = flexible_search(graph, path_pattern("1", "2"), max_length=20, max_window=100)

        self.assertEqual(len(matches), 4)
        for match in matches:
            labels = [(graph.nodes[node]["type"], graph.nodes[node]["label"]) for node in match.path]
            self.assertEqual(labels[0], ("act", "1"))
            self.assertEqual(labels[-1], ("act", "2"))
            self.assertNotIn(("act", "2"), labels[1:-1])


if __name__ == "__main__":
    unittest.main()
