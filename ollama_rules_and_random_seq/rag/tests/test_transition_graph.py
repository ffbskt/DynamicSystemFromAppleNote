from __future__ import annotations

import unittest

from rag.transition_graph import context_by_obs, graph_to_memory_events, memory_to_transition_graph


SAMPLE_MEMORY = {
    "total_energy": 90,
    "open_states": ["0", "4", "8"],
    "novelty_rew": 15,
    "events": [
        {"id": "e0", "n_game": 1, "n_step": 0, "act": 1, "obs": 4, "rew": 0.0, "done": False},
        {"id": "e1", "n_game": 1, "n_step": 1, "act": 1, "obs": 8, "rew": 0.0, "done": False},
        {"id": "bad", "n_game": 1, "n_step": 2, "error": "bad json", "fine": 2},
        {"id": "e2", "n_game": 1, "n_step": 2, "act": 2, "obs": 9, "rew": 0.0, "done": False},
        {"id": "e3", "n_game": 2, "n_step": 0, "act": 0, "obs": 0, "rew": 0.0, "done": False},
        {"id": "e4", "n_game": 2, "n_step": 1, "act": 0, "obs": 0, "rew": 0.0, "done": False},
        {"id": "e5", "n_game": 2, "n_step": 2, "act": 1, "obs": 4, "rew": 0.0, "done": False},
        {"id": "e6", "n_game": 2, "n_step": 3, "act": 1, "obs": 8, "rew": 0.0, "done": False},
        {"id": "e7", "n_game": 2, "n_step": 4, "act": 1, "obs": 12, "rew": 0.0, "done": True},
    ],
}


class TransitionGraphTests(unittest.TestCase):
    def test_memory_builds_full_transition_graph_by_obs_obs_act(self) -> None:
        graph = memory_to_transition_graph(SAMPLE_MEMORY)
        self.assertIn("edge:0->4:act:1", graph["edges"])
        self.assertIn("edge:4->8:act:1", graph["edges"])
        self.assertIn("edge:8->9:act:2", graph["edges"])
        self.assertIn("edge:8->12:act:1", graph["edges"])
        self.assertNotIn("bad", graph["edges"])

    def test_duplicate_transition_merges_count(self) -> None:
        graph = memory_to_transition_graph(SAMPLE_MEMORY)
        edge = graph["edges"]["edge:0->0:act:0"]
        self.assertEqual(edge["count"], 2)
        self.assertEqual(edge["games"], [2])
        self.assertEqual(edge["steps"], [0, 1])

    def test_step_zero_starts_new_episode_even_when_game_number_repeats(self) -> None:
        memory = {
            "events": [
                {"id": "old", "n_game": 1, "n_step": 0, "act": 2, "obs": 1, "rew": 0.0, "done": False},
                {"id": "new", "n_game": 1, "n_step": 0, "act": 1, "obs": 4, "rew": 0.0, "done": False},
            ],
        }
        graph = memory_to_transition_graph(memory)
        self.assertIn("edge:0->1:act:2", graph["edges"])
        self.assertIn("edge:0->4:act:1", graph["edges"])
        self.assertNotIn("edge:1->4:act:1", graph["edges"])

    def test_context_by_obs_returns_neighbours_only(self) -> None:
        graph = memory_to_transition_graph(SAMPLE_MEMORY)
        context = context_by_obs(graph, 8)
        self.assertEqual(context["current_obs"], 8)
        self.assertEqual({edge["id"] for edge in context["outgoing"]}, {"edge:8->9:act:2", "edge:8->12:act:1"})
        self.assertEqual({edge["id"] for edge in context["incoming"]}, {"edge:4->8:act:1"})
        self.assertEqual(context["untried_actions"], [0, 3])
        context_text = str(context)
        self.assertNotIn("edge:0->0:act:0", context_text)

    def test_terminal_zero_is_marked_on_edge(self) -> None:
        graph = memory_to_transition_graph(SAMPLE_MEMORY)
        edge = graph["edges"]["edge:8->12:act:1"]
        self.assertTrue(edge["terminal_zero"])

    def test_graph_to_memory_events_roundtrip_env_events_without_errors(self) -> None:
        graph = memory_to_transition_graph(SAMPLE_MEMORY)
        events = graph_to_memory_events(graph)
        self.assertEqual([event["id"] for event in events], ["e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7"])


if __name__ == "__main__":
    unittest.main()
