#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from collections import Counter
from typing import Any


URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma4:e2b"


def main() -> None:
    specs = [
        ("actions4", [0, 1, 2, 3], 10),
        ("actions4", [0, 1, 2, 3], 50),
        ("actions4", [0, 1, 2, 3], 100),
        ("digits10", list(range(10)), 10),
        ("digits10", list(range(10)), 50),
        ("digits10", list(range(10)), 100),
    ]
    for index, (name, alphabet, length) in enumerate(specs):
        values, parse_source, raw = ask_ollama(alphabet, length, seed=9200 + index)
        values, repair_note = repair_values(values, alphabet, length)
        metrics = analyze(values, alphabet)
        print(
            json.dumps(
                {
                    "name": name,
                    "length": length,
                    "parse_source": parse_source,
                    "repair_note": repair_note,
                    "values": values,
                    "metrics": metrics,
                },
                indent=2,
            )
        )
        print()


def ask_ollama(alphabet: list[int], length: int, *, seed: int) -> tuple[list[int], str, str]:
    messages = [
        {
            "role": "system",
            "content": (
                "Generate a random-looking integer sequence. "
                "Return JSON only: {\"values\":[...]}. "
                "Use only allowed integers. Do not add explanation."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "length": length,
                    "allowed_values": alphabet,
                    "instruction": "Return exactly length integers sampled randomly from allowed_values.",
                },
                separators=(",", ":"),
                sort_keys=True,
            ),
        },
    ]
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "format": "json",
        "think": False,
        "options": {"temperature": 1.0, "seed": seed, "num_predict": max(100, length * 4)},
    }
    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        raw = json.loads(response.read().decode("utf-8"))
    content = (raw.get("message", {}).get("content") or "").strip()
    try:
        parsed = json.loads(content)
        values = [int(item) for item in parsed.get("values", [])]
        parse_source = "json"
    except (TypeError, ValueError, json.JSONDecodeError):
        values = [int(item) for item in re.findall(r"-?\d+", content)]
        parse_source = "regex"
    print(f"# ollama length={length} alphabet={alphabet} elapsed={time.perf_counter() - started:.3f}s raw={content}")
    return values, parse_source, content


def repair_values(values: list[int], alphabet: list[int], length: int) -> tuple[list[int], str | None]:
    allowed = set(alphabet)
    repaired = [value for value in values if value in allowed]
    if len(repaired) >= length:
        note = None if len(repaired) == len(values) and len(values) == length else f"trim/filter from {len(values)} to {length}"
        return repaired[:length], note
    fallback = [alphabet[index % len(alphabet)] for index in range(length - len(repaired))]
    return repaired + fallback, f"padded from {len(repaired)} to {length}"


def analyze(values: list[int], alphabet: list[int]) -> dict[str, Any]:
    count_by_value = Counter(values)
    counts = [count_by_value.get(value, 0) for value in alphabet]
    n = len(values)
    k = len(alphabet)
    expected = n / k
    chi_square = sum(((count - expected) ** 2) / expected for count in counts)
    entropy = shannon_entropy(counts)
    max_entropy = math.log2(k)
    adjacent_repeats = sum(1 for left, right in zip(values, values[1:]) if left == right)
    transitions = Counter(zip(values, values[1:]))
    return {
        "counts": dict(zip(map(str, alphabet), counts)),
        "expected_per_value": expected,
        "chi_square_uniform_frequency": round(chi_square, 3),
        "chi_square_df": k - 1,
        "normalized_entropy": round(entropy / max_entropy if max_entropy else 0.0, 3),
        "adjacent_repeats": adjacent_repeats,
        "adjacent_repeat_rate": round(adjacent_repeats / max(1, n - 1), 3),
        "unique_transitions": len(transitions),
        "possible_transitions": k * k,
        "max_run_length": max_run_length(values),
    }


def shannon_entropy(counts: list[int]) -> float:
    total = sum(counts)
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


def max_run_length(values: list[int]) -> int:
    best = 0
    current = 0
    previous = object()
    for value in values:
        if value == previous:
            current += 1
        else:
            current = 1
            previous = value
        best = max(best, current)
    return best


if __name__ == "__main__":
    main()
