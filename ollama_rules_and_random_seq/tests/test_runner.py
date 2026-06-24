from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from frozen_lake_ollama.memory import EnergyState, EventMemory
from frozen_lake_ollama.runner import (
    latest_run_folder,
    load_memory_checkpoint,
    make_run_paths,
    merge_memory_for_graph,
    rag_context_for_prompt,
    reset_env,
    resolve_checkpoint,
    save_merged_memory,
    step_env,
    summarize_game_events,
)


class RunnerTests(unittest.TestCase):
    def test_run_paths_are_named_by_time_run_dir(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "frozenlake_20260514_120000_123"
            paths = make_run_paths(run_dir)
            self.assertEqual(paths["memory"].name, "frozenlake_20260514_120000_123_memory.json")
            self.assertEqual(paths["actions"].name, "frozenlake_20260514_120000_123_ollama_actions.json")

    def test_env_helpers_support_gymnasium(self) -> None:
        import gymnasium as gym

        env = gym.make("FrozenLake-v1", is_slippery=False)
        try:
            observation, info = reset_env(env)
            self.assertIsInstance(info, dict)
            next_observation, reward, done, info = step_env(env, 1)
            self.assertIsInstance(next_observation, int)
            self.assertIsInstance(observation, int)
            self.assertIsInstance(reward, float)
            self.assertIsInstance(done, bool)
            self.assertIsInstance(info, dict)
        finally:
            env.close()

    def test_summary_lists_actions_and_error_observations(self) -> None:
        summary = summarize_game_events(
            game=1,
            events=[
                {"n_game": 1, "n_step": 0, "error": "bad json"},
                {
                    "n_game": 1,
                    "n_step": 0,
                    "act": 2,
                    "obs": 1,
                    "rew": 0.0,
                    "done": False,
                    "important_memory_fragments_len": 2,
                    "reasons_of_action_len": 1,
                },
                {
                    "n_game": 1,
                    "n_step": 1,
                    "act": 1,
                    "obs": 5,
                    "rew": 0.0,
                    "done": True,
                    "important_memory_fragments_len": 0,
                    "reasons_of_action_len": 3,
                },
                {"n_game": 2, "n_step": 0, "act": 3, "obs": 0, "rew": 0.0, "done": False},
            ],
            steps=2,
            reward=0.0,
            energy=7,
        )
        self.assertEqual(summary["actions"], [2, 1])
        self.assertEqual(summary["observations"], ["er", 1, 5])
        self.assertEqual(summary["important_memory_fragments_len"], [2, 0])
        self.assertEqual(summary["reasons_of_action_len"], [1, 3])
        self.assertIn("actions=[2, 1]", summary["raw_text"])

    def test_load_memory_checkpoint_from_run_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            memory_path = folder / "abc_memory.json"
            memory_path.write_text('{"total_energy": 3, "events": []}', encoding="utf-8")
            loaded = load_memory_checkpoint(folder)
            self.assertEqual(loaded["total_energy"], 3)

    def test_resolve_checkpoint_defaults_to_longest_memory_run_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs = Path(temp_dir)
            older = runs / "frozenlake_20260514_100000_000"
            newer = runs / "frozenlake_20260514_110000_000"
            older.mkdir()
            newer.mkdir()
            (older / "older_memory.json").write_text('{"events": [{"id":"a"}, {"id":"b"}]}', encoding="utf-8")
            (newer / "newer_memory.json").write_text('{"events": [{"id":"c"}]}', encoding="utf-8")
            self.assertEqual(latest_run_folder(runs), older)
            self.assertEqual(resolve_checkpoint("last", runs_dir=runs), older)
            self.assertEqual(resolve_checkpoint("true", runs_dir=runs), older)
            self.assertIsNone(resolve_checkpoint("false", runs_dir=runs))

    def test_merge_memory_for_graph_combines_checkpoint_and_current(self) -> None:
        checkpoint = {
            "total_energy": 0,
            "open_states": ["0"],
            "novelty_rew": 5,
            "events": [{"id": "old", "n_game": 1, "n_step": 0, "act": 1, "obs": 4, "rew": 0, "done": False}],
        }
        memory = EventMemory()
        memory.count_novelty(8, done=False)
        memory.add_event(
            event_id="new",
            game=1,
            step=0,
            act=1,
            obs=8,
            rew=0,
            novelty_rew=5,
            done=False,
            important_memory_fragments_len=0,
            reasons_of_action_len=1,
        )
        merged = merge_memory_for_graph(checkpoint, memory, EnergyState(total=9))
        self.assertEqual([event["id"] for event in merged["events"]], ["old", "new"])
        self.assertEqual(merged["open_states"], ["0", "8"])
        self.assertEqual(merged["novelty_rew"], 10)

    def test_save_merged_memory_is_longer_than_checkpoint(self) -> None:
        checkpoint = {
            "total_energy": 1,
            "open_states": ["0"],
            "novelty_rew": 0,
            "events": [{"id": "old", "n_game": 1, "n_step": 0, "act": 1, "obs": 4, "rew": 0, "done": False}],
        }
        memory = EventMemory()
        memory.add_event(
            event_id="new",
            game=1,
            step=0,
            act=2,
            obs=1,
            rew=0.0,
            novelty_rew=0,
            done=False,
            important_memory_fragments_len=0,
            reasons_of_action_len=1,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_path = Path(temp_dir) / "saved_memory.json"
            saved = save_merged_memory(
                memory_path=memory_path,
                checkpoint_memory=checkpoint,
                current_memory=memory,
                energy=EnergyState(total=9),
            )
            loaded = load_memory_checkpoint(memory_path)
        self.assertEqual([event["id"] for event in saved["events"]], ["old", "new"])
        self.assertEqual(len(loaded["events"]), len(checkpoint["events"]) + 1)

    def test_rag_context_for_prompt_is_small_image_context(self) -> None:
        checkpoint = {
            "events": [
                {"id": "old0", "n_game": 1, "n_step": 0, "act": 1, "obs": 4, "rew": 0, "done": False},
                {"id": "old1", "n_game": 1, "n_step": 1, "act": 1, "obs": 8, "rew": 0, "done": False},
                {"id": "old2", "n_game": 1, "n_step": 2, "act": 2, "obs": 9, "rew": 0, "done": False},
            ]
        }
        context = rag_context_for_prompt(
            checkpoint_memory=checkpoint,
            current_memory=EventMemory(),
            energy=EnergyState(total=9),
            current_obs=4,
            game=1,
        )
        self.assertEqual(context["current_obs"], 4)
        self.assertIn("aN cM", context["graph_image_explanation"])
        self.assertEqual(context["last_5_sequence"], [])
        self.assertNotIn("possible_actions", context)
        self.assertNotIn("full_graph_triplets", context)
        self.assertNotIn("outgoing", context)
        self.assertNotIn("incoming", context)
        self.assertNotIn("events", str(context))

    def test_rag_context_includes_last_5_sequence_from_current_memory(self) -> None:
        memory = EventMemory()
        for step, act, obs in [
            (0, 1, 4),
            (1, 0, 4),
            (2, 1, 8),
            (3, 2, 9),
            (4, 0, 8),
            (5, 2, 9),
        ]:
            memory.add_event(
                event_id=f"e{step}",
                game=2,
                step=step,
                act=act,
                obs=obs,
                rew=0.0,
                novelty_rew=0,
                done=False,
                important_memory_fragments_len=0,
                reasons_of_action_len=1,
            )
        context = rag_context_for_prompt(
            checkpoint_memory=None,
            current_memory=memory,
            energy=EnergyState(total=9),
            current_obs=4,
            game=2,
        )
        self.assertEqual(
            context["last_5_sequence"],
            [
                {"obs": 4, "act": 0, "next_obs": 4, "rew": 0.0},
                {"obs": 4, "act": 1, "next_obs": 8, "rew": 0.0},
                {"obs": 8, "act": 2, "next_obs": 9, "rew": 0.0},
                {"obs": 9, "act": 0, "next_obs": 8, "rew": 0.0},
                {"obs": 8, "act": 2, "next_obs": 9, "rew": 0.0},
            ],
        )

if __name__ == "__main__":
    unittest.main()
