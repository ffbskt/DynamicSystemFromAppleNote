from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
HISTORY_DIR = BASE_DIR / "Analize_history"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def next_history_path(history_dir: Path = HISTORY_DIR) -> Path:
    history_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in history_dir.glob("ah_*.json"):
        match = re.fullmatch(r"ah_(\d+)\.json", path.name)
        if match:
            existing.append(int(match.group(1)))
    return history_dir / f"ah_{(max(existing) + 1) if existing else 1}.json"


def file_line_sample(
    path: Path,
    *,
    sample_lines: int,
    keyword: str | None,
    context: int,
) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return {"mode": "empty", "line_count": 0, "lines": []}

    selected: list[int] = []
    mode = "auto"
    if keyword:
        mode = "keyword"
        needle = keyword.lower()
        for index, line in enumerate(lines):
            if needle in line.lower():
                start = max(0, index - context)
                end = min(len(lines), index + context + 1)
                selected.extend(range(start, end))
    else:
        patterns = ("reward", "done", "obs", "action", "thoughts", "instruction")
        for index, line in enumerate(lines):
            if any(pattern in line for pattern in patterns):
                selected.append(index)

    if not selected:
        selected = list(range(min(len(lines), sample_lines)))

    selected = sorted(dict.fromkeys(selected))[:sample_lines]
    return {
        "mode": mode,
        "line_count": len(lines),
        "keyword": keyword,
        "lines": [
            {"line_no": index + 1, "text": lines[index]}
            for index in selected
        ],
    }


def json_file_summary(path: Path, root: Path) -> dict[str, Any]:
    stat = path.stat()
    summary: dict[str, Any] = {
        "path": str(path.relative_to(root.parent)),
        "bytes": stat.st_size,
    }
    try:
        data = read_json(path)
    except Exception as exc:  # noqa: BLE001 - analyzer records bad files too.
        summary["json_error"] = str(exc)
        return summary

    if isinstance(data, list):
        summary["json_type"] = "list"
        summary["length"] = len(data)
    elif isinstance(data, dict):
        summary["json_type"] = "dict"
        summary["keys"] = list(data.keys())[:50]
        if "string_seq" in data and isinstance(data["string_seq"], list):
            summary["string_seq_length"] = len(data["string_seq"])
        if "instruction_prompt" in data and isinstance(data["instruction_prompt"], dict):
            summary["instruction_keys"] = list(data["instruction_prompt"].keys())
    else:
        summary["json_type"] = type(data).__name__
    return summary


def find_latest_run_dir(run_folder: Path) -> Path | None:
    runs_dir = run_folder / "runs"
    if not runs_dir.exists():
        return None
    candidates = [path for path in runs_dir.iterdir() if path.is_dir()]
    return sorted(candidates)[-1] if candidates else None


def load_string_seq(run_folder: Path) -> tuple[Path | None, list[dict[str, Any]]]:
    latest = find_latest_run_dir(run_folder)
    candidates = []
    if latest:
        candidates.append(latest / "string_seq.json")
    candidates.append(run_folder / "string_seq.json")
    for path in candidates:
        if path.exists():
            data = read_json(path)
            if isinstance(data, list):
                return path, data
    return None, []


def analyze_string_seq(events: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [float(event.get("reward") or 0.0) for event in events]
    positive_events = [event for event in events if float(event.get("reward") or 0.0) > 0]
    times = [
        float(event["time_sec"])
        for event in events
        if isinstance(event, dict) and isinstance(event.get("time_sec"), (int, float))
    ]
    actions = Counter(str(event.get("action")) for event in events if event.get("action") is not None)
    observations = Counter(str(event.get("obs")) for event in events if "obs" in event)
    done_count = sum(1 for event in events if event.get("done") is True)
    instruction_changes = sum(1 for event in events if event.get("instruction_changed"))
    thoughts = [str(event.get("thoughts", "")) for event in events if event.get("thoughts")]

    repeated_obs_runs = []
    current_obs = None
    current_len = 0
    for event in events:
        obs = event.get("obs")
        if obs == current_obs:
            current_len += 1
        else:
            if current_len >= 3:
                repeated_obs_runs.append({"obs": current_obs, "length": current_len})
            current_obs = obs
            current_len = 1
    if current_len >= 3:
        repeated_obs_runs.append({"obs": current_obs, "length": current_len})

    transition_counts: Counter[tuple[str, str, str]] = Counter()
    for previous, current in zip(events, events[1:]):
        transition_counts[
            (
                str(previous.get("obs")),
                str(current.get("action")),
                str(current.get("obs")),
            )
        ] += 1

    step_seconds = [
        later - earlier
        for earlier, later in zip(times, times[1:])
        if later >= earlier
    ]

    episodes = []
    current_episode = []
    for event in events:
        current_episode.append(event)
        if event.get("done") is True:
            episodes.append(current_episode)
            current_episode = []
    if current_episode:
        episodes.append(current_episode)

    episode_summaries = []
    for index, episode in enumerate(episodes, start=1):
        episode_rewards = [float(event.get("reward") or 0.0) for event in episode]
        episode_times = [
            float(event["time_sec"])
            for event in episode
            if isinstance(event.get("time_sec"), (int, float))
        ]
        episode_summaries.append(
            {
                "episode": index,
                "event_count": len(episode),
                "total_reward": sum(episode_rewards),
                "done": episode[-1].get("done") is True if episode else False,
                "duration_sec": max(episode_times) - min(episode_times) if len(episode_times) >= 2 else 0.0,
                "actions": [event.get("action") for event in episode],
                "observations": [event.get("obs") for event in episode],
            }
        )

    stuck_transitions = [
        {"obs": key[0], "action": key[1], "count": count}
        for key, count in transition_counts.most_common()
        if key[0] == key[2] and count >= 2
    ][:20]

    return {
        "event_count": len(events),
        "total_reward": sum(rewards),
        "positive_reward_count": len(positive_events),
        "positive_reward_events": positive_events[:20],
        "done_count": done_count,
        "execution_time_sec": max(times) - min(times) if len(times) >= 2 else 0.0,
        "first_time_sec": min(times) if times else None,
        "last_time_sec": max(times) if times else None,
        "mean_step_wall_sec": statistics.mean(step_seconds) if step_seconds else None,
        "median_step_wall_sec": statistics.median(step_seconds) if step_seconds else None,
        "episode_count": len(episodes),
        "episode_lengths": [len(episode) for episode in episodes],
        "episode_summaries": episode_summaries[:50],
        "action_counts": dict(actions),
        "obs_counts_top": observations.most_common(20),
        "instruction_changes": instruction_changes,
        "thought_count": len(thoughts),
        "thought_examples": thoughts[:10],
        "repeated_obs_runs_top": sorted(
            repeated_obs_runs,
            key=lambda item: item["length"],
            reverse=True,
        )[:20],
        "transition_counts_top": [
            {"from_obs": key[0], "action": key[1], "to_obs": key[2], "count": count}
            for key, count in transition_counts.most_common(30)
        ],
        "stuck_transitions_top": stuck_transitions,
    }


def analyze_run(
    run_folder: Path,
    *,
    comments: str,
    keyword: str | None,
    sample_lines: int,
    context: int,
) -> dict[str, Any]:
    run_folder = run_folder.resolve()
    json_paths = sorted(path for path in run_folder.rglob("*.json") if path.is_file())
    string_seq_path, events = load_string_seq(run_folder)
    string_seq_summary = analyze_string_seq(events)
    json_file_summaries = [json_file_summary(path, run_folder) for path in json_paths]

    sample_paths = []
    if string_seq_path:
        sample_paths.append(string_seq_path)
    latest_run_dir = find_latest_run_dir(run_folder)
    if latest_run_dir and (latest_run_dir / "instruct_prompt_1.json").exists():
        sample_paths.append(latest_run_dir / "instruct_prompt_1.json")
    elif (run_folder / "instruct_prompt_1.json").exists():
        sample_paths.append(run_folder / "instruct_prompt_1.json")

    evidence = []
    if string_seq_summary["positive_reward_count"] == 0:
        evidence.append("No positive reward was found.")
    if string_seq_summary["stuck_transitions_top"]:
        top = string_seq_summary["stuck_transitions_top"][0]
        evidence.append(
            f"Strongest stuck loop: obs {top['obs']} + action {top['action']} repeated "
            f"{top['count']} times without changing obs."
        )
    if string_seq_summary["mean_step_wall_sec"]:
        evidence.append(
            f"Mean wall time per env action was {string_seq_summary['mean_step_wall_sec']:.2f}s."
        )

    if string_seq_summary["positive_reward_count"] == 0 and string_seq_summary["stuck_transitions_top"]:
        opinion = (
            "Run failed because the LLM did not build a reliable transition map. "
            "It repeated actions after evidence showed those actions kept the same observation."
        )
        next_run = (
            "Make the next runner ask/force the model to maintain compact rules like "
            "(obs, action) -> next_obs/reward/done and forbid repeating no-move actions."
        )
    elif string_seq_summary["positive_reward_count"] == 0:
        opinion = "Run failed to find reward; need stronger exploration diagnostics."
        next_run = "Add an explicit exploration/memory rule and inspect state-action coverage."
    else:
        opinion = "Run found reward; compare winning transitions and shorten the policy."
        next_run = "Preserve successful transitions and test whether the model can repeat them faster."

    result = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "comments": comments,
        "target_run": str(run_folder.relative_to(BASE_DIR.parent)) if run_folder.is_relative_to(BASE_DIR.parent) else str(run_folder),
        "latest_run_dir": (
            str(latest_run_dir.relative_to(BASE_DIR.parent))
            if latest_run_dir and latest_run_dir.is_relative_to(BASE_DIR.parent)
            else str(latest_run_dir) if latest_run_dir else None
        ),
        "string_seq_path": (
            str(string_seq_path.relative_to(BASE_DIR.parent))
            if string_seq_path and string_seq_path.is_relative_to(BASE_DIR.parent)
            else str(string_seq_path) if string_seq_path else None
        ),
        "metrics": {
            "json_file_count": len(json_paths),
            "json_total_bytes": sum(path.stat().st_size for path in json_paths),
            "string_seq_events": string_seq_summary["event_count"],
            "total_reward": string_seq_summary["total_reward"],
            "positive_reward_count": string_seq_summary["positive_reward_count"],
            "done_count": string_seq_summary["done_count"],
            "execution_time_sec": string_seq_summary["execution_time_sec"],
            "mean_step_wall_sec": string_seq_summary["mean_step_wall_sec"],
            "episode_count": string_seq_summary["episode_count"],
            "episode_lengths": string_seq_summary["episode_lengths"],
            "action_counts": string_seq_summary["action_counts"],
            "top_observations": string_seq_summary["obs_counts_top"][:5],
            "top_stuck_transitions": string_seq_summary["stuck_transitions_top"][:5],
        },
        "evidence": evidence,
        "opinion": opinion,
        "next_run_hypothesis": next_run,
        "sample_fragments": (
            {
                str(path.relative_to(run_folder)): file_line_sample(
                    path,
                    sample_lines=min(sample_lines, 20),
                    keyword=keyword,
                    context=context,
                )
                for path in sample_paths
            }
            if keyword
            else {}
        ),
    }
    return json_safe(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze Run_[n] output folders and save ah_[n].json history.")
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--comments", default="")
    parser.add_argument("--keyword")
    parser.add_argument("--sample-lines", type=int, default=40)
    parser.add_argument("--context", type=int, default=10)
    parser.add_argument("--history-path", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = analyze_run(
        args.run_folder,
        comments=args.comments,
        keyword=args.keyword,
        sample_lines=args.sample_lines,
        context=args.context,
    )
    history_path = args.history_path or next_history_path()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    metrics = result["metrics"]
    print(f"analysis={history_path}")
    print(f"run={result['target_run']}")
    print(f"json_files={metrics['json_file_count']} bytes={metrics['json_total_bytes']}")
    print(
        "string_seq="
        f"{metrics['string_seq_events']} events reward={metrics['total_reward']} "
        f"positive={metrics['positive_reward_count']} time_sec={metrics['execution_time_sec']:.3f}"
    )
    print(f"top_actions={metrics['action_counts']}")
    print(f"top_obs={metrics['top_observations'][:8]}")
    print(f"opinion={result['opinion']}")


if __name__ == "__main__":
    main()
