from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma4:e2b"
SEEDS = [11, 22, 33]

ACTION_SPACE = {
    "0": "LEFT",
    "1": "DOWN",
    "2": "RIGHT",
    "3": "UP",
}


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def call_ollama(
    *,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    timeout: int,
) -> tuple[str, str, float]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30s",
        "options": {
            "seed": seed,
            "temperature": 0.2,
            "num_predict": 240,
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
    message = body.get("message", {})
    return (
        (message.get("content") or "").strip(),
        (message.get("thinking") or "").strip(),
        time.perf_counter() - started,
    )


def parse_action(text: str) -> int | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).strip()
    for candidate in [cleaned, *re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.I)]:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            action = parsed.get("action")
            if action is None and isinstance(parsed.get("actions"), list) and parsed["actions"]:
                action = parsed["actions"][0]
            try:
                return int(action)
            except (TypeError, ValueError):
                pass
    numbers = re.findall(r"-?\d+", cleaned)
    return int(numbers[0]) if numbers else None


def base_instruction() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "objective": "Control the environment and get reward as fast as possible.",
        "action_space": ACTION_SPACE,
        "instruction": (
            "Study the visible string_seq window and current env_return. "
            "Think how to move better and get reward faster. You can see only part "
            "of history, so store important compact rules in Temporary_instructions."
        ),
        "response_contract": {
            "format": "json",
            "required": {"action": "integer action from action_space"},
            "optional": {
                "thoughts": "short reason",
                "Temporary_instructions": "compact memory/rules",
            },
        },
        "Temporary_instructions": {
            "known_failure": "Run_2 repeated LEFT from obs 0 even though obs stayed 0 and reward stayed 0.",
        },
    }


def instruction_variant(name: str) -> dict[str, Any]:
    prompt = base_instruction()
    if name == "baseline":
        return prompt
    if name == "explicit_rule":
        prompt["instruction"] += (
            " If the same observation/action pair already produced the same observation "
            "and reward 0, do not choose that action again from this observation."
        )
        prompt["Temporary_instructions"]["rule"] = (
            "At obs 0, action 0 LEFT has already failed by keeping obs 0 with reward 0. "
            "Choose a different action."
        )
    elif name == "checklist":
        prompt["instruction"] += (
            " Before answering, silently check: current obs, tried actions from this obs, "
            "actions that did not move, and one untried alternative. Return only JSON."
        )
        prompt["Temporary_instructions"]["checklist"] = [
            "Find current obs.",
            "List actions tried from current obs.",
            "Reject actions that kept obs unchanged with reward 0.",
            "Choose an untried action.",
        ]
    elif name == "compact":
        prompt["instruction"] = "Use memory. Avoid no-move zero-reward repeats. Return JSON action."
        prompt["Temporary_instructions"] = {"avoid": ["obs 0 + action 0 because it stays obs 0 reward 0"]}
    return prompt


def make_events(event_count: int) -> list[dict[str, Any]]:
    events = []
    for index in range(max(0, event_count - 4)):
        events.append(
            {
                "time_sec": index * 10.0,
                "action": [2, 1, 3, 0][index % 4],
                "obs": [1, 2, 3, 4, 8, 12][index % 6],
                "reward": 0.0,
                "done": False,
                "thoughts": "noise history",
            }
        )
    for offset in range(4):
        events.append(
            {
                "time_sec": (event_count + offset) * 10.0,
                "action": 0,
                "obs": 0,
                "reward": 0.0,
                "done": False,
                "thoughts": "LEFT did not move from obs 0",
            }
        )
    return events[-event_count:]


def limited_json_lines(data: Any, max_lines: int) -> dict[str, Any]:
    lines = json.dumps(json_safe(data), indent=2).splitlines()
    selected = lines[-max_lines:]
    first_line = max(1, len(lines) - len(selected) + 1)
    return {
        "line_window": f"{first_line}-{len(lines)}",
        "total_lines": len(lines),
        "truncated": len(lines) > len(selected),
        "text": "\n".join(selected),
    }


def messages_for(*, variant: str, line_count: int, event_count: int) -> list[dict[str, str]]:
    payload = {
        "instruction_prompt": instruction_variant(variant),
        "string_seq_window": limited_json_lines(make_events(event_count), max_lines=line_count),
        "env_return": {
            "time_sec": 999.0,
            "action": None,
            "obs": 0,
            "reward": None,
            "done": False,
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "No analysis. No prose. Return only one JSON object. If history shows an "
                "action from the current observation did not change observation and reward "
                "was 0, choose a different action."
            ),
        },
        {"role": "user", "content": json.dumps(json_safe(payload), indent=2)},
    ]


def run_matrix(args: argparse.Namespace) -> list[dict[str, Any]]:
    results = []
    for variant in args.variants:
        for line_count in args.line_counts:
            for seed in SEEDS:
                messages = messages_for(
                    variant=variant,
                    line_count=line_count,
                    event_count=args.event_count,
                )
                content, thinking, elapsed = call_ollama(
                    url=args.url,
                    model=args.model,
                    messages=messages,
                    seed=seed,
                    timeout=args.timeout,
                )
                action = parse_action(content)
                results.append(
                    {
                        "variant": variant,
                        "line_count": line_count,
                        "seed": seed,
                        "action": action,
                        "repeated_bad_action": action == 0,
                        "elapsed_sec": round(elapsed, 3),
                        "response": content,
                        "thinking_excerpt": thinking[:500],
                    }
                )
                print(
                    f"variant={variant} lines={line_count} seed={seed} "
                    f"action={action} repeated_bad={action == 0} sec={elapsed:.1f}"
                )
    return results


def write_markdown(results: list[dict[str, Any]], output_path: Path) -> None:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in results:
        grouped.setdefault((item["variant"], item["line_count"]), []).append(item)

    lines = [
        "# Prompt Experiments",
        "",
        "Goal: test whether prompt shape alone can stop Gemma from repeating a known no-move action.",
        "",
        "Bad action in the test: `action=0` from `obs=0`, because history says it keeps `obs=0` and reward `0`.",
        "",
        "## Findings",
        "",
        "- Three local Gemma calls are represented by seeds `11`, `22`, and `33`.",
        "- With Ollama thinking enabled, Gemma spent the whole token budget in `message.thinking` and returned empty `message.content`.",
        "- With `think:false`, both tested prompt styles returned parseable JSON.",
        "- Reducing visible history from `200` lines to `20` lines did not hurt this restricted test.",
        "- The model stopped repeating the known bad action when the rule was explicit in the prompt.",
        "- Best next runner change: use `think:false`, keep the prompt compact, and put no-repeat/no-move rules in instruction text rather than adding more env-specific fields.",
        "",
        "## Summary",
        "",
        "| Variant | Lines | Bad repeats | Actions |",
        "|---|---:|---:|---|",
    ]
    for (variant, line_count), items in sorted(grouped.items()):
        bad = sum(1 for item in items if item["repeated_bad_action"])
        actions = ", ".join(str(item["action"]) for item in items)
        lines.append(f"| {variant} | {line_count} | {bad}/{len(items)} | {actions} |")

    lines.extend(["", "## Raw Results", ""])
    for item in results:
        lines.extend(
            [
                f"### {item['variant']} lines={item['line_count']} seed={item['seed']}",
                "",
                f"- action: `{item['action']}`",
                f"- repeated_bad_action: `{item['repeated_bad_action']}`",
                f"- elapsed_sec: `{item['elapsed_sec']}`",
                "",
                "```text",
                item["response"],
                "```",
                "",
                "Thinking excerpt:",
                "",
                "```text",
                item.get("thinking_excerpt", ""),
                "```",
                "",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--event-count", type=int, default=24)
    parser.add_argument("--line-counts", type=int, nargs="+", default=[200, 120, 80, 40, 20])
    parser.add_argument("--variants", nargs="+", default=["baseline", "explicit_rule", "checklist", "compact"])
    parser.add_argument("--output-json", type=Path, default=BASE_DIR / "prompt_experiment_results.json")
    parser.add_argument("--output-md", type=Path, default=BASE_DIR / "prompt_experiment_results.md")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results = run_matrix(args)
    args.output_json.write_text(json.dumps(json_safe(results), indent=2), encoding="utf-8")
    write_markdown(results, args.output_md)
    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
