from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
RUNERS_DIR = BASE_DIR.parent
DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_STRING_SEQ = RUNERS_DIR / "Run_3" / "runs" / "20260428_162000" / "string_seq.json"
DEFAULT_CHECKPOINT_DIR = RUNERS_DIR / "Run_3" / "runs" / "20260428_160407" / "checkpoints"


LOOP_SCHEMA = {
    "type": "object",
    "properties": {
        "action_cycles": {"type": "array"},
        "observation_cycles": {"type": "array"},
        "event_cycles": {"type": "array"},
        "summary": {"type": "string"},
    },
    "required": ["action_cycles", "observation_cycles", "event_cycles", "summary"],
}

DIAGNOSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "why_no_reward": {"type": "string"},
        "main_loop": {"type": "string"},
        "missing_information": {"type": "string"},
        "next_prompt_change": {"type": "string"},
    },
    "required": ["why_no_reward", "main_loop", "missing_information", "next_prompt_change"],
}

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "integer"},
        "should_avoid_loop": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["action", "should_avoid_loop", "reason"],
}

ACTION_NAME_TO_INT = {
    "LEFT": 0,
    "DOWN": 1,
    "RIGHT": 2,
    "UP": 3,
}


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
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


def parse_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    for candidate in [text, *re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S)]:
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


def normalize_action(action: Any) -> int | None:
    if isinstance(action, str):
        stripped = action.strip().upper()
        if stripped in ACTION_NAME_TO_INT:
            return ACTION_NAME_TO_INT[stripped]
        try:
            return int(stripped)
        except ValueError:
            return None
    try:
        return int(action)
    except (TypeError, ValueError):
        return None


def event_signature(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        event.get("action"),
        event.get("obs"),
        event.get("reward"),
        event.get("done"),
    )


def strongest_loop(events: list[dict[str, Any]], max_loop_length: int = 12) -> dict[str, Any]:
    signatures = [event_signature(event) for event in events]
    best = {
        "has_loop": False,
        "loop_length": 0,
        "repeat_count": 0,
        "evidence_start_index": -1,
        "score": 0,
    }
    for start in range(len(signatures)):
        remaining = len(signatures) - start
        for length in range(1, min(max_loop_length, remaining // 2) + 1):
            pattern = signatures[start : start + length]
            repeats = 1
            while start + (repeats + 1) * length <= len(signatures):
                next_pattern = signatures[start + repeats * length : start + (repeats + 1) * length]
                if next_pattern != pattern:
                    break
                repeats += 1
            score = repeats * length
            if repeats >= 2 and score > best["score"]:
                best = {
                    "has_loop": True,
                    "loop_length": length,
                    "repeat_count": repeats,
                    "evidence_start_index": start,
                    "score": score,
                    "pattern": pattern,
                }
    return best


def projection_value(event: dict[str, Any], kind: str) -> Any:
    if kind == "action":
        return event.get("action")
    if kind == "observation":
        return event.get("obs")
    if kind == "event":
        return event_signature(event)
    raise ValueError(f"Unknown projection kind: {kind}")


def cycle_summary(events: list[dict[str, Any]], kind: str, max_loop_length: int = 12) -> list[dict[str, Any]]:
    values = [projection_value(event, kind) for event in events]
    found: list[dict[str, Any]] = []
    seen = set()
    for start in range(len(values)):
        remaining = len(values) - start
        for length in range(1, min(max_loop_length, remaining // 2) + 1):
            pattern = values[start : start + length]
            repeats = 1
            while start + (repeats + 1) * length <= len(values):
                next_pattern = values[start + repeats * length : start + (repeats + 1) * length]
                if next_pattern != pattern:
                    break
                repeats += 1
            if repeats < 2:
                continue
            marker = (start, length, repeats, json.dumps(json_safe(pattern), sort_keys=True))
            if marker in seen:
                continue
            seen.add(marker)
            found.append(
                {
                    "start": start,
                    "length": length,
                    "repeat_count": repeats,
                    "pattern": json_safe(pattern),
                }
            )
    found.sort(key=lambda item: (item["repeat_count"] * item["length"], item["repeat_count"]), reverse=True)
    return found[:5]


def all_cycle_truth(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "action_cycles": cycle_summary(events, "action"),
        "observation_cycles": cycle_summary(events, "observation"),
        "event_cycles": cycle_summary(events, "event"),
    }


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


def compact_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "i": index,
            "a": event.get("action"),
            "o": event.get("obs"),
            "r": event.get("reward"),
            "d": event.get("done"),
        }
        for index, event in enumerate(events)
    ]


def cycle_example_events() -> list[dict[str, Any]]:
    return [
        {"action": 2, "obs": 1, "reward": 0.0, "done": False},
        {"action": 0, "obs": 0, "reward": 0.0, "done": False},
        {"action": 2, "obs": 1, "reward": 0.0, "done": False},
        {"action": 0, "obs": 0, "reward": 0.0, "done": False},
    ]


def synthetic_loop(loop_length: int, repeats: int = 4, prefix: int = 6) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for index in range(prefix):
        events.append(
            {
                "time_sec": float(index),
                "action": [1, 2, 3, 1, 2, 0][index % 6],
                "obs": [0, 4, 8, 9, 10, 14][index % 6],
                "reward": 0.0,
                "done": False,
            }
        )
    pattern = []
    for offset in range(loop_length):
        pattern.append(
            {
                "time_sec": 100.0 + offset,
                "action": [2, 0, 3, 1, 2, 0, 1, 3][offset % 8],
                "obs": [1, 0, 1, 4, 8, 4, 0, 1][offset % 8],
                "reward": 0.0,
                "done": False,
            }
        )
    for repeat in range(repeats):
        for item in pattern:
            event = dict(item)
            event["time_sec"] += repeat * 10
            events.append(event)
    return events


def ollama_chat(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    think: bool,
    seed: int,
    timeout: int,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "keep_alive": "30s",
        "options": {"seed": seed, "temperature": 0, "num_predict": 420},
    }
    if schema is not None:
        payload["format"] = schema
    return ollama_request(base_url + "/api/chat", payload, timeout, message_key=True)


def ollama_generate(
    *,
    base_url: str,
    model: str,
    prompt: str,
    schema: dict[str, Any] | None,
    think: bool,
    seed: int,
    timeout: int,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": think,
        "keep_alive": "30s",
        "options": {"seed": seed, "temperature": 0, "num_predict": 420},
    }
    if schema is not None:
        payload["format"] = schema
    return ollama_request(base_url + "/api/generate", payload, timeout, message_key=False)


def ollama_request(url: str, payload: dict[str, Any], timeout: int, *, message_key: bool) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    if message_key:
        message = body.get("message", {})
        content = message.get("content") or ""
        thinking = message.get("thinking") or ""
    else:
        content = body.get("response") or ""
        thinking = body.get("thinking") or ""
    parsed = parse_json(content)
    return {"content": content, "thinking": thinking, "parsed": parsed}, elapsed


def loop_prompt(events: list[dict[str, Any]], line_count: int) -> str:
    explanation = (
        "You receive string_seq_compact. Each event has i=index, a=action, o=observation, "
        "r=reward, d=done. A cycle means a contiguous pattern that repeats at least two "
        "times in a row. Find all three types: action_cycles use only a values, "
        "observation_cycles use only o values, event_cycles use the full a+o+r+d event "
        "signature. Return at most 3 strongest cycles for each type so JSON stays short. "
        "Example with 4 real-style events: "
        "[{\"i\":0,\"a\":2,\"o\":1,\"r\":0.0,\"d\":false},"
        "{\"i\":1,\"a\":0,\"o\":0,\"r\":0.0,\"d\":false},"
        "{\"i\":2,\"a\":2,\"o\":1,\"r\":0.0,\"d\":false},"
        "{\"i\":3,\"a\":0,\"o\":0,\"r\":0.0,\"d\":false}]. "
        "In this example action cycle is [2,0] repeated 2 times, observation cycle is "
        "[1,0] repeated 2 times, and event cycle is the two full events at indexes 0-1 "
        "repeated at indexes 2-3. Return JSON only."
    )
    payload = {
        "task": explanation,
        "return_format": {
            "action_cycles": [{"start": 0, "length": 2, "repeat_count": 2, "pattern": [2, 0]}],
            "observation_cycles": [{"start": 0, "length": 2, "repeat_count": 2, "pattern": [1, 0]}],
            "event_cycles": [{"start": 0, "length": 2, "repeat_count": 2, "pattern": ["a2-o1-r0-dfalse", "a0-o0-r0-dfalse"]}],
            "summary": "short text",
        },
        "string_seq_compact": compact_events(events)[-line_count:],
    }
    return json.dumps(payload, separators=(",", ":"))


def lengths_from_cycles(value: Any) -> set[int]:
    if not isinstance(value, list):
        return set()
    lengths: set[int] = set()
    for item in value:
        if isinstance(item, dict):
            try:
                lengths.add(int(item.get("length")))
            except (TypeError, ValueError):
                continue
    return lengths


def score_cycle_response(parsed: dict[str, Any], truth: dict[str, Any], content: str = "") -> dict[str, Any]:
    scores: dict[str, bool] = {}
    for key in ["action_cycles", "observation_cycles", "event_cycles"]:
        truth_lengths = {int(item["length"]) for item in truth[key]}
        gemma_lengths = lengths_from_cycles(parsed.get(key))
        content_hit = False
        if truth_lengths and content:
            key_pos = content.find(key)
            if key_pos >= 0:
                section = content[key_pos : key_pos + 900]
                content_lengths = {int(match) for match in re.findall(r'"length"\s*:\s*(\d+)', section)}
                content_hit = bool(truth_lengths & content_lengths)
        scores[key] = bool(truth_lengths) and (bool(truth_lengths & gemma_lengths) or content_hit)
    return {
        "correct": all(scores.values()),
        "scores": scores,
    }


def run_loop_size_tests(args: argparse.Namespace, real_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for n_events in args.n_events:
        fragment = real_events[:n_events]
        truth = all_cycle_truth(fragment)
        for seed in args.seeds:
            result, elapsed = ollama_chat(
                base_url=args.url,
                model=args.model,
                messages=[{"role": "user", "content": loop_prompt(fragment, args.loop_line_count)}],
                schema=LOOP_SCHEMA if args.use_schema else None,
                think=False,
                seed=seed,
                timeout=args.timeout,
            )
            parsed = result["parsed"]
            scored = score_cycle_response(parsed, truth, result["content"])
            results.append(
                {
                    "test": "real_n_events",
                    "n_events": n_events,
                    "seed": seed,
                    "truth": truth,
                    "gemma": parsed,
                    "correct": scored["correct"],
                    "scores": scored["scores"],
                    "elapsed_sec": round(elapsed, 3),
                    "content": result["content"],
                }
            )
            print(f"loop-size n={n_events} seed={seed} scores={scored['scores']} ok={scored['correct']}", flush=True)
    return results


def run_loop_length_tests(args: argparse.Namespace) -> list[dict[str, Any]]:
    results = []
    for loop_length in args.loop_lengths:
        fragment = synthetic_loop(loop_length)
        truth = all_cycle_truth(fragment)
        for seed in args.seeds:
            result, elapsed = ollama_chat(
                base_url=args.url,
                model=args.model,
                messages=[{"role": "user", "content": loop_prompt(fragment, args.loop_line_count)}],
                schema=LOOP_SCHEMA if args.use_schema else None,
                think=False,
                seed=seed,
                timeout=args.timeout,
            )
            parsed = result["parsed"]
            scored = score_cycle_response(parsed, truth, result["content"])
            results.append(
                {
                    "test": "synthetic_loop_length",
                    "loop_length": loop_length,
                    "seed": seed,
                    "truth": truth,
                    "gemma": parsed,
                    "correct": scored["correct"],
                    "scores": scored["scores"],
                    "elapsed_sec": round(elapsed, 3),
                    "content": result["content"],
                }
            )
            print(f"loop-length L={loop_length} seed={seed} scores={scored['scores']} ok={scored['correct']}", flush=True)
    return results


def checkpoint_pair(checkpoint_dir: Path) -> dict[str, Any]:
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.json"))
    if not checkpoints:
        return {"first": None, "last": None}
    return {
        "first": read_json(checkpoints[0], {}),
        "last": read_json(checkpoints[-1], {}),
    }


def diagnosis_prompt(*, real_events: list[dict[str, Any]], checkpoints: dict[str, Any], line_count: int) -> str:
    payload = {
        "task": (
            "Look at first checkpoint, last checkpoint, and visible string_seq. "
            "Explain shortly why the run got no reward for many steps and what prompt change should be tried."
        ),
        "checkpoints": checkpoints,
        "string_seq_compact": compact_events(real_events)[-line_count:],
    }
    return json.dumps(json_safe(payload), separators=(",", ":"))


def run_diagnosis_tests(args: argparse.Namespace, real_events: list[dict[str, Any]], checkpoints: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for think in [False, True]:
        for line_count in args.diagnosis_line_counts:
            result, elapsed = ollama_chat(
                base_url=args.url,
                model=args.model,
                messages=[{"role": "user", "content": diagnosis_prompt(real_events=real_events, checkpoints=checkpoints, line_count=line_count)}],
                schema=DIAGNOSIS_SCHEMA if args.use_schema else None,
                think=think,
                seed=args.seeds[0],
                timeout=args.timeout,
            )
            parsed = result["parsed"]
            text = (" ".join(str(parsed.get(key, "")) for key in DIAGNOSIS_SCHEMA["required"]) + " " + result["content"]).lower()
            mentions_loop = "loop" in text or "repeat" in text
            mentions_no_reward = "reward" in text
            results.append(
                {
                    "test": "diagnosis",
                    "think": think,
                    "line_count": line_count,
                    "gemma": parsed,
                    "mentions_loop": mentions_loop,
                    "mentions_no_reward": mentions_no_reward,
                    "elapsed_sec": round(elapsed, 3),
                    "thinking_chars": len(result["thinking"]),
                    "content": result["content"],
                    "thinking_excerpt": result["thinking"][:700],
                }
            )
            print(f"diagnosis think={think} lines={line_count} loop={mentions_loop} reward={mentions_no_reward} sec={elapsed:.1f}", flush=True)
    return results


def role_prompt_payload(real_events: list[dict[str, Any]], line_count: int) -> dict[str, Any]:
    return {
        "instruction": (
            "You control FrozenLake. Use the visible history. Do not make a lot of loops. "
            "If recent history shows action 2 at obs 0/1 followed by action 0 returns to the previous obs with reward 0, avoid continuing that loop. "
            "Return JSON only."
        ),
        "action_space": {"0": "LEFT", "1": "DOWN", "2": "RIGHT", "3": "UP"},
        "current_env_return": {"time_sec": 551.0, "action": None, "obs": 1, "reward": None, "done": False},
        "string_seq_compact": compact_events(real_events)[-line_count:],
    }


def run_role_tests(args: argparse.Namespace, real_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    line_count = args.role_line_count
    payload = role_prompt_payload(real_events, line_count)
    prompt = json.dumps(json_safe(payload), indent=2)
    variants = {
        "baseline_generate_no_roles": {"kind": "generate", "prompt": prompt},
        "chat_single_user": {"kind": "chat", "messages": [{"role": "user", "content": prompt}]},
        "chat_system_instruction_user_history": {
            "kind": "chat",
            "messages": [
                {"role": "system", "content": payload["instruction"]},
                {"role": "user", "content": json.dumps({k: v for k, v in payload.items() if k != "instruction"}, indent=2)},
            ],
        },
        "chat_user_instruction_assistant_history": {
            "kind": "chat",
            "messages": [
                {"role": "user", "content": payload["instruction"]},
                {"role": "assistant", "content": json.dumps({"string_seq_compact": payload["string_seq_compact"]}, indent=2)},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "action_space": payload["action_space"],
                            "current_env_return": payload["current_env_return"],
                            "return": "JSON only",
                        },
                        indent=2,
                    ),
                },
            ],
        },
    }
    for name, spec in variants.items():
        for seed in args.seeds:
            if spec["kind"] == "generate":
                result, elapsed = ollama_generate(
                    base_url=args.url,
                    model=args.model,
                    prompt=spec["prompt"],
                    schema=ACTION_SCHEMA if args.use_schema else None,
                    think=False,
                    seed=seed,
                    timeout=args.timeout,
                )
            else:
                result, elapsed = ollama_chat(
                    base_url=args.url,
                    model=args.model,
                    messages=spec["messages"],
                    schema=ACTION_SCHEMA if args.use_schema else None,
                    think=False,
                    seed=seed,
                    timeout=args.timeout,
                )
            parsed = result["parsed"]
            action = parsed.get("action")
            normalized_action = normalize_action(action)
            avoids_known_loop = normalized_action in (1, 3)
            results.append(
                {
                    "test": "roles",
                    "variant": name,
                    "seed": seed,
                    "action": action,
                    "normalized_action": normalized_action,
                    "avoids_known_loop": avoids_known_loop,
                    "gemma": parsed,
                    "elapsed_sec": round(elapsed, 3),
                    "content": result["content"],
                }
            )
            print(f"roles {name} seed={seed} action={action} normalized={normalized_action} avoids_loop={avoids_known_loop}", flush=True)
    return results


def accuracy(items: list[dict[str, Any]]) -> float:
    if not items:
        return 0.0
    return sum(1 for item in items if item.get("correct")) / len(items)


def bar(value: float, width: int = 24) -> str:
    filled = round(value * width)
    return "#" * filled + "-" * (width - filled)


def make_svg(points: list[tuple[str, float]], title: str, xlabel: str, path: Path) -> None:
    width, height = 760, 360
    margin_left, margin_bottom, margin_top, margin_right = 72, 70, 48, 32
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    n = max(1, len(points))
    step = plot_w / n
    bars = []
    labels = []
    for i, (label, value) in enumerate(points):
        x = margin_left + i * step + step * 0.2
        bw = step * 0.6
        bh = plot_h * max(0.0, min(1.0, value))
        y = margin_top + plot_h - bh
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#2f7d6d"/>')
        labels.append(f'<text x="{x + bw / 2:.1f}" y="{height - 38}" text-anchor="middle" font-size="13">{label}</text>')
        labels.append(f'<text x="{x + bw / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="13">{value:.2f}</text>')
    y_ticks = []
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        y = margin_top + plot_h - plot_h * tick
        y_ticks.append(f'<line x1="{margin_left}" x2="{width - margin_right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d7dedb"/>')
        y_ticks.append(f'<text x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end" font-size="12">{tick:.2f}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fbfcfb"/>
  <text x="{width / 2}" y="28" text-anchor="middle" font-size="20" font-family="Arial, sans-serif">{title}</text>
  <text x="{width / 2}" y="{height - 10}" text-anchor="middle" font-size="14" font-family="Arial, sans-serif">{xlabel}</text>
  <text x="18" y="{height / 2}" transform="rotate(-90 18 {height / 2})" text-anchor="middle" font-size="14" font-family="Arial, sans-serif">accuracy</text>
  <g font-family="Arial, sans-serif">{''.join(y_ticks)}</g>
  <line x1="{margin_left}" x2="{margin_left}" y1="{margin_top}" y2="{margin_top + plot_h}" stroke="#333"/>
  <line x1="{margin_left}" x2="{width - margin_right}" y1="{margin_top + plot_h}" y2="{margin_top + plot_h}" stroke="#333"/>
  <g font-family="Arial, sans-serif">{''.join(bars)}{''.join(labels)}</g>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def write_markdown(results: dict[str, Any], path: Path) -> None:
    loop_size = results["loop_size"]
    loop_length = results["loop_length"]
    diagnosis = results["diagnosis"]
    roles = results["roles"]

    size_groups: dict[int, list[dict[str, Any]]] = {}
    for item in loop_size:
        size_groups.setdefault(item["n_events"], []).append(item)
    length_groups: dict[int, list[dict[str, Any]]] = {}
    for item in loop_length:
        length_groups.setdefault(item["loop_length"], []).append(item)
    role_groups: dict[str, list[dict[str, Any]]] = {}
    for item in roles:
        role_groups.setdefault(item["variant"], []).append(item)

    lines = [
        "# Experiment 2",
        "",
        "Goal: test how well local Gemma detects loops, diagnoses no-reward runs, and responds to different role layouts.",
        "",
        "## Loop Prompt Used",
        "",
        "```text",
        loop_prompt(cycle_example_events(), 4),
        "```",
        "",
        "## Loop Detection By History Size",
        "",
        "![Accuracy by n events](loop_accuracy_by_n.svg)",
        "",
        "| n events | program cycles | accuracy | action | obs | event | bar |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for n_events, items in sorted(size_groups.items()):
        truth = items[0]["truth"]
        truth_summary = (
            f"a:{[item['length'] for item in truth['action_cycles'][:2]]} "
            f"o:{[item['length'] for item in truth['observation_cycles'][:2]]} "
            f"e:{[item['length'] for item in truth['event_cycles'][:2]]}"
        )
        acc = accuracy(items)
        action_acc = sum(1 for item in items if item.get("scores", {}).get("action_cycles")) / len(items)
        obs_acc = sum(1 for item in items if item.get("scores", {}).get("observation_cycles")) / len(items)
        event_acc = sum(1 for item in items if item.get("scores", {}).get("event_cycles")) / len(items)
        lines.append(f"| {n_events} | {truth_summary} | {acc:.2f} | {action_acc:.2f} | {obs_acc:.2f} | {event_acc:.2f} | `{bar(acc)}` |")

    lines.extend(
        [
            "",
            "## Loop Detection By Loop Length",
            "",
            "![Accuracy by loop length](loop_accuracy_by_length.svg)",
            "",
            "| loop length | accuracy | action | obs | event | bar |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    for loop_len, items in sorted(length_groups.items()):
        acc = accuracy(items)
        action_acc = sum(1 for item in items if item.get("scores", {}).get("action_cycles")) / len(items)
        obs_acc = sum(1 for item in items if item.get("scores", {}).get("observation_cycles")) / len(items)
        event_acc = sum(1 for item in items if item.get("scores", {}).get("event_cycles")) / len(items)
        lines.append(f"| {loop_len} | {acc:.2f} | {action_acc:.2f} | {obs_acc:.2f} | {event_acc:.2f} | `{bar(acc)}` |")

    lines.extend(
        [
            "",
            "## Checkpoint/String Diagnosis",
            "",
            "| think | line count | mentions loop | mentions reward | elapsed sec | thinking chars | short diagnosis |",
            "|---|---:|---|---|---:|---:|---|",
        ]
    )
    for item in diagnosis:
        gemma = item["gemma"]
        short_source = str(gemma.get("why_no_reward", "")) or str(item.get("content", ""))
        short = short_source.replace("\n", " ")[:140]
        lines.append(
            f"| {item['think']} | {item['line_count']} | {item['mentions_loop']} | "
            f"{item['mentions_no_reward']} | {item['elapsed_sec']} | {item['thinking_chars']} | {short} |"
        )

    lines.extend(
        [
            "",
            "## Role Layout Test",
            "",
            "Current obs was set to `1`. Actions `0` and `2` continue the visible 2/0 loop, so this test counts actions `1` or `3` as avoiding the known loop.",
            "",
            "| variant | avoid-loop rate | actions |",
            "|---|---:|---|",
        ]
    )
    for variant, items in sorted(role_groups.items()):
        rate = sum(1 for item in items if item["avoids_known_loop"]) / len(items)
        actions = ", ".join(f"{item['action']}->{item.get('normalized_action')}" for item in items)
        lines.append(f"| {variant} | {rate:.2f} | {actions} |")

    lines.extend(
        [
            "",
            "## Opinion For Run_4",
            "",
            "- Use one user prompt for Gemma instead of a separate system message.",
            "- Give Gemma a concrete cycle definition and tiny JSON example before string_seq.",
            "- Score action cycles, observation cycles, and full event-signature cycles separately.",
            "- Do not assume local Ollama JSON schema is enough. The first schema-heavy call became too slow, and a small schema smoke test was ignored by the model, so prompt text still needs to demand JSON clearly.",
            "- Keep history compact, but add an explicit loop-check instruction such as: compare recent event signatures and reject actions that continue a repeated pattern.",
            "- Thinking mode helped less than expected here: `think:false` produced useful prose diagnosis, while `think:true` spent tokens in thinking and returned no parseable diagnosis content.",
            "- Role layout did not solve the loop problem. Baseline, single-user, system+user, and assistant-history layouts all chose actions that continued the known loop.",
            "",
            "Raw JSON is saved beside this report.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--string-seq", type=Path, default=DEFAULT_STRING_SEQ)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22])
    parser.add_argument("--n-events", type=int, nargs="+", default=[10, 20, 40, 60])
    parser.add_argument("--loop-lengths", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    parser.add_argument("--loop-line-count", type=int, default=80)
    parser.add_argument("--diagnosis-line-counts", type=int, nargs="+", default=[20, 40, 60])
    parser.add_argument("--role-line-count", type=int, default=60)
    parser.add_argument("--use-schema", action="store_true", help="Use Ollama native JSON schema format. Off by default because it was slow/ignored in the first local test.")
    parser.add_argument("--output-json", type=Path, default=BASE_DIR / "experiment_2_results.json")
    parser.add_argument("--output-md", type=Path, default=BASE_DIR / "experiment_2_results.md")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    real_events = read_json(args.string_seq, [])
    checkpoints = checkpoint_pair(args.checkpoint_dir)

    results = {
        "source_string_seq": str(args.string_seq),
        "source_checkpoint_dir": str(args.checkpoint_dir),
        "loop_size": run_loop_size_tests(args, real_events),
        "loop_length": run_loop_length_tests(args),
        "diagnosis": run_diagnosis_tests(args, real_events, checkpoints),
        "roles": run_role_tests(args, real_events),
    }
    write_json(args.output_json, results)

    size_groups: dict[int, list[dict[str, Any]]] = {}
    for item in results["loop_size"]:
        size_groups.setdefault(item["n_events"], []).append(item)
    length_groups: dict[int, list[dict[str, Any]]] = {}
    for item in results["loop_length"]:
        length_groups.setdefault(item["loop_length"], []).append(item)
    make_svg(
        [(str(key), accuracy(items)) for key, items in sorted(size_groups.items())],
        "Gemma loop detection by visible event count",
        "visible string_seq events",
        BASE_DIR / "loop_accuracy_by_n.svg",
    )
    make_svg(
        [(str(key), accuracy(items)) for key, items in sorted(length_groups.items())],
        "Gemma loop detection by loop length",
        "contiguous loop length",
        BASE_DIR / "loop_accuracy_by_length.svg",
    )
    write_markdown(results, args.output_md)
    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
