from __future__ import annotations

import unittest

from paths.Transport import (
    all_matches,
    apply_transport,
    build_action_pattern_graph,
    build_loop_transfer_structure,
    build_two_node_cycle_transfer_structure,
)
from paths.logic import ALL, AND, OR
from paths.policys import (
    all_edges_policy,
    bind_variables,
    deterministic_all_policy,
    deterministic_first_policy,
    generate_pairs,
    no_self_policy,
    self_only_policy,
)


class LogicTest(unittest.TestCase):
    def test_all_and_or(self) -> None:
        self.assertEqual(ALL(["a1", "a2"]), ["a1", "a2"])
        self.assertEqual(OR(["a1", "a2"], ["a2", "a3"]), ["a1", "a2", "a3"])
        self.assertEqual(AND(["a1", "a2", "a3"], ["a2", "a3", "a4"]), ["a2", "a3"])


class PolicyTest(unittest.TestCase):
    def test_deterministic_first_policy_takes_first_node(self) -> None:
        bindings = bind_variables(["$X"], ["a1", "a2", "a3"], deterministic_first_policy())
        self.assertEqual(bindings, {"$X": ["a1"]})

    def test_deterministic_all_policy_takes_all_nodes(self) -> None:
        bindings = bind_variables(["$X"], ["a1", "a2", "a3"], deterministic_all_policy())
        self.assertEqual(bindings, {"$X": ["a1", "a2", "a3"]})

    def test_deterministic_first_policy_for_two_variables_is_one_to_one(self) -> None:
        bindings = bind_variables(["$X1", "$X2"], ["a1", "a2", "a3"], deterministic_first_policy())
        self.assertEqual(bindings, {"$X1": ["a1"], "$X2": ["a2"]})

    def test_generation_policies(self) -> None:
        self.assertEqual(generate_pairs(["a1", "a2"], ["a1", "a2"], all_edges_policy()), [
            ("a1", "a1"), ("a1", "a2"), ("a2", "a1"), ("a2", "a2")
        ])
        self.assertEqual(generate_pairs(["a1", "a2"], ["a1", "a2"], self_only_policy()), [
            ("a1", "a1"), ("a2", "a2")
        ])
        self.assertEqual(generate_pairs(["a1", "a2"], ["a1", "a2"], no_self_policy()), [
            ("a1", "a2"), ("a2", "a1")
        ])


class TransportTest(unittest.TestCase):
    def test_initial_graph_matches_all_actions(self) -> None:
        graph = build_action_pattern_graph()
        self.assertEqual(all_matches(graph), ["a1", "a2", "a3", "a4"])

    def test_first_node_loop_transport(self) -> None:
        run = apply_transport(
            build_action_pattern_graph(),
            build_loop_transfer_structure(),
            deterministic_first_policy(),
            all_edges_policy(),
        )
        en_nodes = [node for node, data in run.result_graph.nodes(data=True) if data.get("type") == "En"]
        self.assertEqual(run.bindings, {"$X": ["a1"]})
        self.assertEqual(len(en_nodes), 1)
        self.assertTrue(run.result_graph.has_edge("a1", en_nodes[0]))
        self.assertTrue(run.result_graph.has_edge(en_nodes[0], "a1"))

    def test_all_node_loop_transport_generates_all_edges(self) -> None:
        run = apply_transport(
            build_action_pattern_graph(),
            build_loop_transfer_structure(),
            deterministic_all_policy(),
            all_edges_policy(),
        )
        en_nodes = [node for node, data in run.result_graph.nodes(data=True) if data.get("type") == "En"]
        self.assertEqual(len(en_nodes), 16)

    def test_two_node_cycle_first_policy(self) -> None:
        run = apply_transport(
            build_action_pattern_graph(),
            build_two_node_cycle_transfer_structure(),
            deterministic_first_policy(),
            all_edges_policy(),
        )
        generated_pairs = {
            (source, target)
            for source, edge_node, data in run.result_graph.edges(data=True)
            if data.get("type") == "N" and run.result_graph.nodes[source].get("type") == "act"
            for _, target, next_data in run.result_graph.out_edges(edge_node, data=True)
            if next_data.get("type") == "N" and run.result_graph.nodes[target].get("type") == "act"
        }
        self.assertEqual(run.bindings, {"$X1": ["a1"], "$X2": ["a2"]})
        self.assertEqual(generated_pairs, {("a1", "a2"), ("a2", "a1")})


if __name__ == "__main__":
    unittest.main()
