from __future__ import annotations

import json
import unittest

from frozen_lake_ollama.ollama_reason_analize import (
    UNKNOWN_ACTION_SCORE,
    action_scores_by_obs,
    compose_reason_analysis_text,
)


class OllamaReasonAnalizeTests(unittest.TestCase):
    def test_action_scores_prefer_unknown_and_less_visited_reward_path(self) -> None:
        graph = {
            "nodes": {
                "obs:0": {"obs": 0},
                "obs:1": {"obs": 1},
                "obs:2": {"obs": 2},
                "obs:3": {"obs": 3},
            },
            "edges": {
                "edge:0->1:act:0": {
                    "from_obs": 0,
                    "to_obs": 1,
                    "act": 0,
                    "count": 9,
                    "best_rew": 0.0,
                    "terminal_zero": False,
                },
                "edge:0->2:act:1": {
                    "from_obs": 0,
                    "to_obs": 2,
                    "act": 1,
                    "count": 1,
                    "best_rew": 0.0,
                    "terminal_zero": False,
                },
                "edge:2->3:act:2": {
                    "from_obs": 2,
                    "to_obs": 3,
                    "act": 2,
                    "count": 1,
                    "best_rew": 1.0,
                    "terminal_zero": False,
                },
                "edge:0->3:act:3": {
                    "from_obs": 0,
                    "to_obs": 3,
                    "act": 3,
                    "count": 1,
                    "best_rew": 0.0,
                    "terminal_zero": True,
                },
            },
        }
        scores = action_scores_by_obs(graph)
        self.assertEqual(scores["1"][0], UNKNOWN_ACTION_SCORE)
        self.assertGreater(scores["0"][1], scores["0"][0])
        self.assertLess(scores["0"][3], scores["0"][0])

    def test_reason_analysis_aligns_step_obs_action_and_text(self) -> None:
        payload = {"step": 4, "obs": 8}
        actions_data = {
            "actions": [
                {
                    "kind": "internal",
                    "prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "{}"}],
                    "ollama_answer": '{"actions":[0,1,2,3]}',
                },
                {
                    "prompt": [{"role": "system", "content": ""}, {"role": "user", "content": json.dumps(payload)}],
                    "ollama_answer": json.dumps(
                        {
                            "reasons_of_action": ["use low-count edge"],
                            "action": 2,
                        }
                    ),
                }
            ]
        }
        scores = {"8": {0: -1.0, 1: -10.0, 2: 0.5, 3: 0.1}}
        lines = compose_reason_analysis_text(actions_data, scores)
        self.assertEqual(lines[0], "step=4 obs=8 action=2 score=0.500 best_action=2 best_score=0.500")
        self.assertEqual(lines[1], "use low-count edge")

    def test_qlearn_style_utility_solves_full_deterministic_frozenlake(self) -> None:
        graph = _deterministic_frozenlake_graph()
        scores = action_scores_by_obs(graph, iterations=50)
        state = 0
        path = []
        for _ in range(12):
            action = max(scores[str(state)], key=lambda item: scores[str(state)][item])
            next_state, reward, done = _frozenlake_step(state, action)
            path.append((state, action, next_state))
            state = next_state
            if done:
                break

        self.assertEqual(state, 15, path)
        self.assertEqual(path[-1], (14, 2, 15))
        self.assertGreater(scores["14"][2], scores["14"][0])
        self.assertGreater(scores["8"][2], scores["8"][1])


def _deterministic_frozenlake_graph() -> dict[str, dict]:
    holes = {5, 7, 11, 12}
    goal = 15
    graph = {
        "nodes": {f"obs:{state}": {"obs": state} for state in range(16)},
        "edges": {},
    }
    for state in range(16):
        if state in holes or state == goal:
            continue
        for action in [0, 1, 2, 3]:
            next_state, reward, done = _frozenlake_step(state, action)
            graph["edges"][f"edge:{state}->{next_state}:act:{action}"] = {
                "from_obs": state,
                "to_obs": next_state,
                "act": action,
                "count": 1,
                "best_rew": reward,
                "terminal_zero": done and reward == 0.0,
            }
    return graph


def _frozenlake_step(state: int, action: int) -> tuple[int, float, bool]:
    holes = {5, 7, 11, 12}
    goal = 15
    if state in holes or state == goal:
        return state, 0.0, True

    row, col = divmod(state, 4)
    if action == 0:
        col = max(0, col - 1)
    elif action == 1:
        row = min(3, row + 1)
    elif action == 2:
        col = min(3, col + 1)
    elif action == 3:
        row = max(0, row - 1)
    next_state = row * 4 + col
    reward = 1.0 if next_state == goal else 0.0
    return next_state, reward, next_state in holes or next_state == goal


if __name__ == "__main__":
    unittest.main()
