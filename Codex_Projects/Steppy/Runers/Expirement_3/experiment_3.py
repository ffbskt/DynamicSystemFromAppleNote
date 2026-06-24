from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
RUNERS_DIR = BASE_DIR.parent
DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_RUN_DIR = RUNERS_DIR / "Run_7" / "runs" / "20260429_104637"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def parse_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    for candidate in [text, *re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)]:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    loose = re.search(r"\{.*\}", text, flags=re.S)
    if loose:
        try:
            parsed = json.loads(loose.group(0))
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def ollama_chat(
    *,
    url: str,
    model: str,
    prompt: str,
    seed: int,
    temperature: float,
    num_predict: int,
    timeout: int,
) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "keep_alive": "30s",
        "options": {
            "seed": seed,
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (body.get("message", {}).get("content") or "").strip(), time.perf_counter() - started


def sequence_before(events: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    return [
        {
            "i": i,
            "a": event.get("action"),
            "o": event.get("obs"),
            "r": event.get("reward"),
            "d": event.get("done"),
        }
        for i, event in enumerate(events[:index])
    ]


def infer_issue(events: list[dict[str, Any]], index: int) -> dict[str, Any]:
    event = events[index]
    previous = events[:index]
    same_action_obs = 0
    for old in reversed(previous):
        if old.get("action") == event.get("action") and old.get("obs") == event.get("obs") and old.get("reward") == 0:
            same_action_obs += 1
        else:
            break
    action_counts: dict[str, int] = {}
    for old in previous:
        action_counts[str(old.get("action"))] = action_counts.get(str(old.get("action")), 0) + 1
    return {
        "chosen_action": event.get("action"),
        "result_obs": event.get("obs"),
        "result_reward": event.get("reward"),
        "result_done": event.get("done"),
        "same_action_same_obs_streak_before_result": same_action_obs,
        "previous_action_counts": action_counts,
        "likely_bad": same_action_obs >= 1 or bool(event.get("done") and event.get("reward") == 0),
    }


def review_prompt(events: list[dict[str, Any]], index: int) -> str:
    event = events[index]
    payload = {
        "task": (
            "You are reviewing one bad decision from an LLM-controlled RL run. "
            "Carefully explain whether the analyst suggested a correct next observation/action, "
            "what the action model understood, why the chosen action was wrong or right, "
            "and evaluate all alternative actions 0,1,2,3. Be concrete."
        ),
        "action_space": {"0": "LEFT", "1": "DOWN", "2": "RIGHT", "3": "UP"},
        "history_before_decision": sequence_before(events, index),
        "chosen_event_after_env_step": {
            "index": index,
            "action": event.get("action"),
            "obs": event.get("obs"),
            "reward": event.get("reward"),
            "done": event.get("done"),
        },
        "analyst_output": event.get("analyst_output", ""),
        "action_model_output": event.get("action_model_output", ""),
        "known_issue_from_program": infer_issue(events, index),
        "return_format": {
            "analyst_suggested_good_direction": "yes/no/unclear + why",
            "action_model_understanding": "what it understood or missed",
            "why_chosen_action_failed_or_succeeded": "concrete explanation",
            "alternatives": [
                {"action": 0, "fit": "good/bad/unknown", "reason": "why"},
                {"action": 1, "fit": "good/bad/unknown", "reason": "why"},
                {"action": 2, "fit": "good/bad/unknown", "reason": "why"},
                {"action": 3, "fit": "good/bad/unknown", "reason": "why"},
            ],
            "better_action": "0/1/2/3 or unknown",
            "prompt_bug": "what prompt allowed this mistake",
        },
    }
    return json.dumps(json_safe(payload), indent=2)


def summarize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, event in enumerate(events):
        action_output = event.get("action_model_output", "")
        analyst_output = event.get("analyst_output", "")
        parsed = parse_json_object(action_output)
        choose_rows = re.findall(
            r'"action"\s*:\s*([0-3])\s*,(?:(?!\{).)*?"decision"\s*:\s*"choose"',
            action_output,
            flags=re.I | re.S,
        )
        rows.append(
            {
                "index": index,
                "action": event.get("action"),
                "obs": event.get("obs"),
                "reward": event.get("reward"),
                "done": event.get("done"),
                "parse_warning": event.get("parse_warning"),
                "action_model_json_parse_ok": bool(parsed),
                "choose_rows_detected": choose_rows,
                "analyst_mentions_stuck": "stuck" in analyst_output.lower(),
                "analyst_mentions_cycle": "cycle" in analyst_output.lower(),
                "action_model_mentions_stuck": "stuck" in action_output.lower(),
                "action_model_mentions_reject": "reject" in action_output.lower(),
                "program_issue": infer_issue(events, index),
                "analyst_excerpt": analyst_output[:1000],
                "action_model_excerpt": action_output[:1200],
            }
        )
    return rows


def write_markdown(results: dict[str, Any], output_md: Path) -> None:
    lines = [
        "# Experiment 3",
        "",
        "Goal: inspect Run_7 step by step: what analyst suggested, what action model understood, and why bad actions were still chosen.",
        "",
        f"Source run: `{results['run_dir']}`",
        "",
        "## Step Summary",
        "",
        "| i | action | obs | reward | done | parse ok | choose rows | analyst cycle | action stuck | likely bad |",
        "|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for row in results["step_summary"]:
        lines.append(
            f"| {row['index']} | {row['action']} | {row['obs']} | {row['reward']} | {row['done']} | "
            f"{row['action_model_json_parse_ok']} | {row['choose_rows_detected']} | "
            f"{row['analyst_mentions_cycle']} | {row['action_model_mentions_stuck']} | "
            f"{row['program_issue']['likely_bad']} |"
        )

    lines.extend(["", "## Self Review Samples", ""])
    for item in results["self_reviews"]:
        lines.extend(
            [
                f"### Event {item['index']}",
                "",
                f"- chosen action: `{item['chosen_action']}`",
                f"- obs/reward/done: `{item['obs']}`, `{item['reward']}`, `{item['done']}`",
                f"- elapsed_sec: `{item['elapsed_sec']}`",
                "",
                "```text",
                item["review_output"],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## Findings",
            "",
            "- The action model outputs are often truncated JSON, so Run_7 mostly used regex fallback rather than parsed JSON.",
            "- The analyst usually notices cycles in broad terms, but the action model often labels repeated zero-reward actions as `unknown` or acceptable.",
            "- The action model can say it must reject stuck actions while still choosing the stuck action in the truncated/partial table.",
            "- The next prompt should force a much shorter action-model answer or use a separate verifier that only checks the chosen action against the last few events.",
        ]
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--review-indices", type=int, nargs="+", default=[1, 4, 7])
    parser.add_argument("--output-json", type=Path, default=BASE_DIR / "experiment_3_results.json")
    parser.add_argument("--output-md", type=Path, default=BASE_DIR / "experiment_3_results.md")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    events = read_json(args.run_dir / "string_seq.json")
    results: dict[str, Any] = {
        "run_dir": str(args.run_dir),
        "step_summary": summarize_events(events),
        "self_reviews": [],
    }
    for index in args.review_indices:
        if index < 0 or index >= len(events):
            continue
        prompt = review_prompt(events, index)
        content, elapsed = ollama_chat(
            url=args.url,
            model=args.model,
            prompt=prompt,
            seed=3300 + index,
            temperature=0.1,
            num_predict=900,
            timeout=args.timeout,
        )
        event = events[index]
        results["self_reviews"].append(
            {
                "index": index,
                "chosen_action": event.get("action"),
                "obs": event.get("obs"),
                "reward": event.get("reward"),
                "done": event.get("done"),
                "elapsed_sec": round(elapsed, 3),
                "review_output": content,
                "parsed_review": parse_json_object(content),
            }
        )
        print(f"reviewed event={index} sec={elapsed:.1f}")

    write_json(args.output_json, results)
    write_markdown(results, args.output_md)
    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
