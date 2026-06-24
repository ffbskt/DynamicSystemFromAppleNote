from __future__ import annotations

import sys
import unittest
from pathlib import Path

import networkx as nx

RUN_DIR = Path(__file__).resolve().parent
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))

from pointer import MemoryPointer, PointerAgent, PointerGoal, goal_matches_node, memory_context_window


class PointerTests(unittest.TestCase):
    def test_pointer_starts_on_latest_observation(self) -> None:
        graph = _small_memory_graph()

        pointer = MemoryPointer.start(graph)

        self.assertEqual(pointer.current_node, "m:9")
        self.assertEqual(pointer.current_obs(graph), "1")

    def test_vision_returns_same_observation_nodes_in_context(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        self.assertEqual(pointer.vision(graph), ["m:1", "m:9"])

    def test_context_window_respects_limit(self) -> None:
        graph = _small_memory_graph()

        window = memory_context_window(graph, "m:9", limit=3)

        self.assertEqual(len(window), 3)
        self.assertIn("m:9", window)

    def test_glue_vision_creates_pattern_and_ea_links(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        stats = pointer.glue_vision(graph)

        self.assertEqual(stats.pointer_name, "pointer1_exact")
        self.assertEqual(stats.pattern_node, "Pattern:obs:1")
        self.assertEqual(stats.ep_node, "Ep:obs:1")
        self.assertEqual(stats.matched_nodes, 2)
        self.assertEqual(stats.ea_nodes, 2)
        self.assertEqual(stats.created_nodes, 4)
        self.assertEqual(stats.created_edges, 9)
        self.assertTrue(_has_edge(graph, "Ep:obs:1", "Pattern:obs:1", "T", "pattern"))
        for memory_node in ("m:1", "m:9"):
            ea_node = f"Ea:{memory_node}"
            self.assertTrue(_has_edge(graph, memory_node, ea_node, "T", "Ea"))
            self.assertTrue(_has_edge(graph, ea_node, "Ep:obs:1", "T", "Ep"))
            self.assertTrue(_has_edge(graph, ea_node, "Pattern:obs:1", "T", "vision_pattern"))
            self.assertTrue(_has_edge(graph, memory_node, "Pattern:obs:1", "M", "match"))

    def test_glue_vision_is_idempotent(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        pointer.glue_vision(graph)
        second = pointer.glue_vision(graph)

        self.assertEqual(second.created_nodes, 0)
        self.assertEqual(second.created_edges, 0)
        self.assertEqual(second.ea_nodes, 2)

    def test_pattern_collection_has_three_generalization_levels(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        patterns = pointer.pattern_collection(graph)

        self.assertEqual(
            [(pattern.name, pattern.label, pattern.node_type, pattern.match_label, pattern.match_type) for pattern in patterns],
            [
                ("pointer1_exact", "1", "obs", "1", "obs"),
                ("pointer2_type_wildcard", "$X", "obs", None, "obs"),
                ("pointer3_any_wildcard", "$X", "$X", None, None),
            ],
        )

    def test_glue_collection_creates_exact_type_and_any_pointer_patterns(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        stats = pointer.glue_collection(graph)

        by_name = {item.pointer_name: item for item in stats}
        self.assertEqual(by_name["pointer1_exact"].matched_nodes, 2)
        self.assertEqual(by_name["pointer2_type_wildcard"].matched_nodes, 3)
        self.assertEqual(by_name["pointer3_any_wildcard"].matched_nodes, 12)

        type_pattern = "Pattern:pointer2_type_wildcard:type:obs:label:$X"
        any_pattern = "Pattern:pointer3_any_wildcard:type:$X:label:$X"
        self.assertTrue(_has_edge(graph, "Ep:pointer2_type_wildcard:type:obs:label:$X", type_pattern, "T", "pattern"))
        self.assertTrue(_has_edge(graph, "Ep:pointer3_any_wildcard:type:$X:label:$X", any_pattern, "T", "pattern"))

        for memory_node in ("m:1", "m:5", "m:9"):
            ea_node = f"Ea:pointer2_type_wildcard:{memory_node}"
            self.assertTrue(_has_edge(graph, memory_node, ea_node, "T", "Ea"))
            self.assertTrue(_has_edge(graph, ea_node, type_pattern, "T", "vision_pattern"))
            self.assertTrue(_has_edge(graph, memory_node, type_pattern, "M", "match"))

        for memory_node in [f"m:{index}" for index in range(12)]:
            ea_node = f"Ea:pointer3_any_wildcard:{memory_node}"
            self.assertTrue(_has_edge(graph, memory_node, ea_node, "T", "Ea"))
            self.assertTrue(_has_edge(graph, ea_node, any_pattern, "T", "vision_pattern"))
            self.assertTrue(_has_edge(graph, memory_node, any_pattern, "M", "match"))

    def test_pointer_collection_returns_self_agents_with_motion_memory(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        agents = pointer.agents(graph)
        for agent in agents:
            self.assertIsInstance(agent, PointerAgent)
            self.assertEqual(agent.source_node, "m:9")
            self.assertEqual(len(agent.context_nodes), 12)
            self.assertEqual(agent.trajectories, [])
            self.assertEqual(agent.energy_score, 0.0)

        by_name = {agent.pointer_name: agent for agent in agents}
        self.assertEqual(by_name["pointer1_exact"].start_nodes, ("m:1", "m:9"))
        self.assertEqual(by_name["pointer2_type_wildcard"].start_nodes, ("m:1", "m:5", "m:9"))
        self.assertEqual(len(by_name["pointer3_any_wildcard"].start_nodes), 12)

        trajectories = by_name["pointer1_exact"].move(graph)

        self.assertEqual(len(trajectories), 4)
        self.assertEqual(by_name["pointer1_exact"].motion_count, 12)
        self.assertEqual(by_name["pointer1_exact"].energy_score, -0.012)
        self.assertEqual(by_name["pointer1_exact"].summary(graph).start_nodes, 2)
        self.assertEqual(by_name["pointer1_exact"].summary(graph).motion_count, 12)

    def test_trajectory_collection_moves_splits_and_stops_on_same_pointer(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        stats = pointer.trajectory_collection(graph)

        by_name = {item.pointer_name: item for item in stats}
        self.assertEqual(by_name["pointer1_exact"].start_nodes, 2)
        self.assertEqual(by_name["pointer1_exact"].motion_count, 12)
        self.assertEqual(by_name["pointer1_exact"].energy_score, -0.012)
        self.assertEqual(by_name["pointer1_exact"].trajectory_count, 4)
        self.assertEqual(by_name["pointer1_exact"].longest.length, 4)
        self.assertEqual(by_name["pointer1_exact"].longest.cost, -0.004)
        self.assertEqual(by_name["pointer1_exact"].longest.path[:3], ("m:1", "m:4", "m:5"))
        self.assertEqual(by_name["pointer2_type_wildcard"].trajectory_count, 5)
        self.assertEqual(by_name["pointer2_type_wildcard"].longest.length, 2)
        self.assertEqual(by_name["pointer3_any_wildcard"].trajectory_count, 11)
        self.assertEqual(by_name["pointer3_any_wildcard"].longest.length, 1)

    def test_glue_trajectory_collection_groups_same_wildcard_trajectories(self) -> None:
        graph = _small_memory_graph()
        pointer = MemoryPointer.start(graph, window_size=20)

        stats = pointer.glue_trajectory_collection(graph)

        by_name = {item.pointer_name: item for item in stats}
        self.assertEqual(by_name["pointer1_exact"].glued_trajectory_count, 4)
        self.assertEqual(by_name["pointer2_type_wildcard"].glued_trajectory_count, 4)
        self.assertEqual(by_name["pointer3_any_wildcard"].glued_trajectory_count, 4)
        self.assertGreater(by_name["pointer2_type_wildcard"].created_nodes, 0)
        self.assertGreater(by_name["pointer2_type_wildcard"].created_edges, 0)

        trajectory_eps = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("type") == "$Ep" and data.get("pattern_type") == "pointer_trajectory"
        ]
        self.assertEqual(len(trajectory_eps), 12)

    def test_goal_matches_node_for_target_obs_and_reward(self) -> None:
        graph = _small_memory_graph()

        self.assertTrue(goal_matches_node(graph, "m:9", PointerGoal(kind="get_obs", target_label="1")))
        self.assertTrue(goal_matches_node(graph, "m:10", PointerGoal(kind="get_reward", target_label="1.0")))
        self.assertFalse(goal_matches_node(graph, "m:5", PointerGoal(kind="get_obs", target_label="1")))


def _small_memory_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    nodes = [
        ("m:0", {"label": "0", "type": "act", "step": 0}),
        ("m:1", {"label": "1", "type": "obs", "step": 0}),
        ("m:2", {"label": "0.0", "type": "rew", "step": 0}),
        ("m:3", {"label": "False", "type": "done", "step": 0}),
        ("m:4", {"label": "2", "type": "act", "step": 1}),
        ("m:5", {"label": "2", "type": "obs", "step": 1}),
        ("m:6", {"label": "0.0", "type": "rew", "step": 1}),
        ("m:7", {"label": "False", "type": "done", "step": 1}),
        ("m:8", {"label": "3", "type": "act", "step": 2}),
        ("m:9", {"label": "1", "type": "obs", "step": 2}),
        ("m:10", {"label": "1.0", "type": "rew", "step": 2}),
        ("m:11", {"label": "True", "type": "done", "step": 2}),
    ]
    graph.add_nodes_from(nodes)
    graph.add_edge("m:0", "m:1", type="N", role="act_obs")
    graph.add_edge("m:1", "m:2", type="N", role="obs_rew")
    graph.add_edge("m:2", "m:3", type="N", role="rew_done")
    graph.add_edge("m:1", "m:4", type="N", role="next_action")
    graph.add_edge("m:4", "m:5", type="N", role="act_obs")
    graph.add_edge("m:5", "m:6", type="N", role="obs_rew")
    graph.add_edge("m:6", "m:7", type="N", role="rew_done")
    graph.add_edge("m:5", "m:8", type="N", role="next_action")
    graph.add_edge("m:8", "m:9", type="N", role="act_obs")
    graph.add_edge("m:9", "m:10", type="N", role="obs_rew")
    graph.add_edge("m:10", "m:11", type="N", role="rew_done")
    return graph


def _has_edge(graph: nx.MultiDiGraph, source: str, target: str, edge_type: str, role: str) -> bool:
    return any(
        data.get("type") == edge_type and data.get("role") == role
        for data in graph.get_edge_data(source, target, default={}).values()
    )


if __name__ == "__main__":
    unittest.main()
