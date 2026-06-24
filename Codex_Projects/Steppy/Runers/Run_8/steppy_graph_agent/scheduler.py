from __future__ import annotations


class Scheduler:
    def choose_branch(self, *, energy: int, memory_size: int, last_reward: float, last_eval_score: float | None = None) -> str:
        if energy <= 0:
            return "stop"
        if memory_size > 50:
            return "memory_action_path"
        if last_eval_score is not None and last_eval_score < 0 and energy > 5:
            return "memory_action_path"
        return "env_action_path"

