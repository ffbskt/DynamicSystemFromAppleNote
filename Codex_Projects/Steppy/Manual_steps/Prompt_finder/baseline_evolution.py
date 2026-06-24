from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Callable


MAX_PROMPT_TOKENS = 50
DEFAULT_PROMPT = (
    "Study prior context, infer rules, test hypotheses, act carefully, "
    "learn from outcomes, avoid repeated mistakes."
)

MUTATIONS = {
    "Study": ["Review", "Analyze"],
    "prior context": ["history", "local memory", "past outcomes"],
    "infer rules": ["find patterns", "infer hidden rules"],
    "test hypotheses": ["try useful experiments", "probe uncertainty"],
    "act carefully": ["act deliberately", "choose carefully"],
    "learn from outcomes": ["update from feedback", "learn from results"],
    "avoid repeated mistakes": ["avoid repeats", "do not repeat failures"],
}


def token_count(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _best_prompt_path(agent_dir: Path) -> Path:
    return agent_dir / "best_prompt"


def _state_path(agent_dir: Path) -> Path:
    return agent_dir / "prompt_finder_state.json"


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _append_row(path: Path, row: dict) -> None:
    fieldnames = [
        "iteration",
        "start_global_iteration",
        "end_global_iteration",
        "score",
        "total_reward",
        "steps",
        "successes",
        "prompt",
    ]
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _best_scored_prompt(agent_dir: Path) -> str:
    rows = _read_rows(_best_prompt_path(agent_dir))
    scored = []
    for row in rows:
        try:
            scored.append((float(row.get("score", "-inf")), row.get("prompt", "")))
        except ValueError:
            continue
    if not scored:
        return DEFAULT_PROMPT
    return max(scored, key=lambda item: item[0])[1] or DEFAULT_PROMPT


def _mutate(prompt: str, seed: int) -> str:
    rng = random.Random(seed)
    keys = list(MUTATIONS)
    rng.shuffle(keys)
    for key in keys:
        if key in prompt:
            candidate = prompt.replace(key, rng.choice(MUTATIONS[key]), 1)
            if token_count(candidate) <= MAX_PROMPT_TOKENS:
                return candidate
    return prompt


def start_iteration(agent_dir, log_history_path) -> dict:
    agent_dir = Path(agent_dir)
    log_history_path = Path(log_history_path)
    agent_dir.mkdir(parents=True, exist_ok=True)

    history = _load_json(log_history_path, [])
    rows = _read_rows(_best_prompt_path(agent_dir))
    iteration = len(rows) + 1
    base_prompt = _best_scored_prompt(agent_dir)
    prompt = base_prompt if iteration == 1 else _mutate(base_prompt, len(history) + iteration)

    state = {
        "iteration": iteration,
        "start_global_iteration": len(history),
        "prompt": prompt,
    }
    _save_json(_state_path(agent_dir), state)
    return state


def build_prompt(
    task: str,
    prompt_history: str,
    event: str,
    *,
    agent_dir,
    agent_get_prompt: Callable[[str, str, str], str],
) -> str:
    state = _load_json(_state_path(Path(agent_dir)), None)
    strategy = state["prompt"] if state else DEFAULT_PROMPT
    base_prompt = agent_get_prompt(task, prompt_history, event)
    return f"Strategy: {strategy}\n{base_prompt}"


def score_logs(logs: list[dict]) -> dict:
    total_reward = 0.0
    successes = 0
    for item in logs:
        event = item.get("event", "")
        reward_match = re.search(r"reward=([0-9.]+)", event)
        done_match = re.search(r"done=(True|False)", event)
        reward = float(reward_match.group(1)) if reward_match else 0.0
        done = done_match and done_match.group(1) == "True"
        total_reward += reward
        if done and reward > 0:
            successes += 1
    score = total_reward * 100.0 + successes * 10.0 - len(logs) * 0.1
    return {
        "score": round(score, 4),
        "total_reward": round(total_reward, 4),
        "steps": len(logs),
        "successes": successes,
    }


def finish_iteration(agent_dir, log_history_path) -> dict:
    agent_dir = Path(agent_dir)
    log_history_path = Path(log_history_path)
    state = _load_json(_state_path(agent_dir), None)
    if state is None:
        raise RuntimeError("Prompt finder iteration was not started.")

    history = _load_json(log_history_path, [])
    start = state["start_global_iteration"]
    new_logs = history[start:]
    metrics = score_logs(new_logs)
    row = {
        "iteration": state["iteration"],
        "start_global_iteration": start,
        "end_global_iteration": len(history),
        "prompt": state["prompt"],
        **metrics,
    }
    _append_row(_best_prompt_path(agent_dir), row)
    return row
