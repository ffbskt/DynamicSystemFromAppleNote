from __future__ import annotations

import random
import statistics
import unittest

from project_ds import (
    ActionGraph,
    MemoryGraph,
    add_next_action_standard,
    add_next_event_standard,
    edge_label_list,
    env_step,
    generate_x_loop_graph,
    insert_actions,
    run_action_graph,
)


def _glue_count(x_graph: dict, role: str) -> int:
    return sum(1 for edge in x_graph["etr_edges"] if edge.get("role") == role)


def _step_edges(x_graph: dict) -> list:
    return [edge for edge in x_graph["etr_edges"] if edge.get("role") == "step"]


class GenerateXLoopGraphTest(unittest.TestCase):
    def test_a_immediate_stop_produces_only_x0(self) -> None:
        """A. `w_stop=1.0` makes the pointer exit on the first visit."""
        x_graph = generate_x_loop_graph(
            random.Random(0), w_continue=0.0, w_stop=1.0, max_steps=5
        )

        self.assertEqual([node["id"] for node in x_graph["etr_nodes"]], ["x:0"])
        self.assertEqual(_step_edges(x_graph), [])
        self.assertEqual(_glue_count(x_graph, "glue_etr_to_pattern"), 1)
        self.assertEqual(_glue_count(x_graph, "transport_pattern_to_etr"), 1)
        self.assertEqual(
            x_graph["trace"], [{"step": 0, "decision": "exit", "cause": "sampled"}]
        )

    def test_b_single_loop_step_under_max_steps_cap(self) -> None:
        """B. `w_continue=1.0, max_steps=1` materialises one successor then caps out."""
        x_graph = generate_x_loop_graph(
            random.Random(0), w_continue=1.0, w_stop=0.0, max_steps=1
        )

        self.assertEqual([node["id"] for node in x_graph["etr_nodes"]], ["x:0", "x:1"])
        step_edges = _step_edges(x_graph)
        self.assertEqual(len(step_edges), 1)
        self.assertEqual((step_edges[0]["from"], step_edges[0]["to"]), ("x:0", "x:1"))
        self.assertEqual(_glue_count(x_graph, "glue_etr_to_pattern"), 2)
        self.assertEqual(_glue_count(x_graph, "transport_pattern_to_etr"), 2)
        self.assertEqual(
            x_graph["trace"][-1], {"step": 1, "decision": "exit", "cause": "max_steps"}
        )

    def test_c_chain_of_four_with_max_steps_three(self) -> None:
        """C. `w_continue=1.0, max_steps=3` produces a chain of four `$X` positions."""
        x_graph = generate_x_loop_graph(
            random.Random(0), w_continue=1.0, w_stop=0.0, max_steps=3
        )

        self.assertEqual(
            [node["id"] for node in x_graph["etr_nodes"]],
            ["x:0", "x:1", "x:2", "x:3"],
        )
        step_edges = _step_edges(x_graph)
        self.assertEqual(
            [(edge["from"], edge["to"]) for edge in step_edges],
            [("x:0", "x:1"), ("x:1", "x:2"), ("x:2", "x:3")],
        )
        self.assertEqual(_glue_count(x_graph, "glue_etr_to_pattern"), 4)
        self.assertEqual(_glue_count(x_graph, "transport_pattern_to_etr"), 4)

    def test_d_prefix_monotonicity_under_deterministic_loop(self) -> None:
        """D. With `w_continue=1.0`, output for k is a prefix of output for k+1."""
        graphs = [
            generate_x_loop_graph(
                random.Random(0), w_continue=1.0, w_stop=0.0, max_steps=k
            )
            for k in (1, 2, 3)
        ]

        for smaller, larger in zip(graphs, graphs[1:]):
            smaller_ids = [node["id"] for node in smaller["etr_nodes"]]
            larger_ids = [node["id"] for node in larger["etr_nodes"]]
            self.assertEqual(larger_ids[: len(smaller_ids)], smaller_ids)

            smaller_steps = [
                (edge["from"], edge["to"]) for edge in _step_edges(smaller)
            ]
            larger_steps = [
                (edge["from"], edge["to"]) for edge in _step_edges(larger)
            ]
            self.assertEqual(larger_steps[: len(smaller_steps)], smaller_steps)

    def test_e_same_seed_and_policy_reproduces_graph(self) -> None:
        """E. Same `(seed, weights, max_steps)` produces an equal dict."""
        first = generate_x_loop_graph(
            random.Random(42), w_continue=0.7, w_stop=0.3, max_steps=5
        )
        second = generate_x_loop_graph(
            random.Random(42), w_continue=0.7, w_stop=0.3, max_steps=5
        )
        self.assertEqual(first, second)

    def test_f_w_continue_shifts_mean_length(self) -> None:
        """F. Raising `w_continue` raises the mean chain length over many seeds."""

        def mean_length(w: float) -> float:
            lengths = []
            for seed in range(200):
                graph = generate_x_loop_graph(
                    random.Random(seed),
                    w_continue=w,
                    w_stop=1.0 - w,
                    max_steps=20,
                )
                lengths.append(len(graph["etr_nodes"]))
            return statistics.mean(lengths)

        self.assertGreater(mean_length(0.9), mean_length(0.1) + 1.0)


class ActionRuntimeTest(unittest.TestCase):
    def test_insert_actions_replaces_each_etr_position_with_action_option(self) -> None:
        """Every materialised `$X` becomes an `act_option`; step edges carry over."""
        x_graph = generate_x_loop_graph(
            random.Random(3), w_continue=1.0, w_stop=0.0, max_steps=2
        )
        action_graph = insert_actions(x_graph, random.Random(4), actions=(0, 1, 2, 3))

        self.assertEqual(len(action_graph.nodes), len(x_graph["etr_nodes"]))
        self.assertEqual(len(action_graph.edges), len(_step_edges(x_graph)))
        self.assertTrue(all(node["type"] == "act_option" for node in action_graph.nodes))
        self.assertTrue(all(node["label"] in {"0", "1", "2", "3"} for node in action_graph.nodes))
        self.assertEqual(
            {node["template_id"] for node in action_graph.nodes},
            {"x:0", "x:1", "x:2"},
        )
        self.assertTrue(
            all("template_from" in edge and "template_to" in edge for edge in action_graph.edges)
        )
        self.assertTrue(edge_label_list(action_graph.to_dict()))

    def test_add_next_action_and_event_use_standard_memory_shape(self) -> None:
        """Stable contract: previous obs -> act -> obs -> rew -> done; no direct obs -> done."""
        memory_graph = MemoryGraph()

        add_next_action_standard(memory_graph, {"label": "1", "source_option_id": "a:down"})
        add_next_event_standard(memory_graph, env_step(memory_graph))
        add_next_action_standard(memory_graph, {"label": "2", "source_option_id": "a:right"})
        add_next_event_standard(memory_graph, env_step(memory_graph))

        roles = [edge["role"] for edge in memory_graph.edges]
        self.assertEqual(roles.count("act_obs"), 2)
        self.assertEqual(roles.count("obs_rew"), 2)
        self.assertEqual(roles.count("rew_done"), 2)
        self.assertEqual(roles.count("next_action"), 1)
        self.assertNotIn("obs_done", roles)

        nodes = {node["id"]: node for node in memory_graph.nodes}
        for edge in memory_graph.edges:
            if edge["role"] == "next_action":
                self.assertEqual(nodes[edge["from"]]["type"], "obs")
                self.assertEqual(nodes[edge["to"]]["type"], "act")
            if edge["role"] == "rew_done":
                self.assertEqual(nodes[edge["from"]]["type"], "rew")
                self.assertEqual(nodes[edge["to"]]["type"], "done")

        self.assertEqual(memory_graph.step, 2)
        self.assertEqual(memory_graph.current_obs, 5)
        self.assertTrue(memory_graph.previous_done)

    def test_run_action_graph_builds_standard_memory_from_generated_family(self) -> None:
        """Full example: pointer-walk `$Etr` -> inserted actions -> env run -> memory graph."""
        x_graph = generate_x_loop_graph(
            random.Random(8), w_continue=1.0, w_stop=0.0, max_steps=3
        )
        action_graph = insert_actions(x_graph, random.Random(9))

        memory_graph, elapsed = run_action_graph(action_graph, steps=4)

        summary = memory_graph.summary()
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(summary["actions"], 4)
        self.assertEqual(summary["events"], 4)
        self.assertEqual(summary["node_count"], 16)
        self.assertEqual(summary["edge_count"], 15)
        self.assertEqual([edge["role"] for edge in memory_graph.edges].count("next_action"), 3)
        self.assertTrue(set(summary["action_counts"]).issubset({"0", "1", "2", "3"}))

    def test_run_action_graph_accepts_agentic_action_graph_object(self) -> None:
        """Later an agent can provide ActionGraph directly; memory/env functions stay standard."""
        action_graph = ActionGraph(
            nodes=[
                {"id": "a:0", "label": "1", "type": "act_option"},
                {"id": "a:1", "label": "2", "type": "act_option"},
            ],
            edges=[
                {"from": "a:0", "to": "a:1", "type": "N", "weight": 1.0, "role": "agent_next"},
                {"from": "a:1", "to": "a:0", "type": "N", "weight": 1.0, "role": "agent_next"},
            ],
            rng=random.Random(0),
        )

        memory_graph, _elapsed = run_action_graph(action_graph, steps=3)

        action_labels = [node["label"] for node in memory_graph.nodes if node["type"] == "act"]
        self.assertEqual(action_labels, ["1", "2", "1"])
        self.assertEqual([node["type"] for node in memory_graph.nodes[:4]], ["act", "obs", "rew", "done"])


if __name__ == "__main__":
    unittest.main()
