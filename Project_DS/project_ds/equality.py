from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

from .action_runtime import MemoryGraph


OBJECT_KINDS = ("transition", "forbidden_obs", "min_revisits")


def random_object(rng: random.Random, memory_graphs: list[MemoryGraph]) -> dict[str, Any]:
    """Factory: pick a random object kind and draw params from observed labels."""
    obs_labels = sorted({n["label"] for m in memory_graphs for n in m.nodes if n["type"] == "obs"})
    act_labels = sorted({n["label"] for m in memory_graphs for n in m.nodes if n["type"] == "act"})
    kind = rng.choice(OBJECT_KINDS)
    if kind == "transition":
        return {
            "kind": "transition",
            "obs_in": rng.choice(obs_labels),
            "act": rng.choice(act_labels),
            "obs_out": rng.choice(obs_labels),
        }
    if kind == "forbidden_obs":
        return {"kind": "forbidden_obs", "label": rng.choice(obs_labels)}
    return {"kind": "min_revisits", "min": rng.randint(1, 3)}


def match_object(obj: dict[str, Any], memory: MemoryGraph) -> dict[str, Any]:
    """Return witness data for `obj` against one trajectory."""
    if obj["kind"] == "transition":
        return _match_transition(obj, memory)
    if obj["kind"] == "forbidden_obs":
        return _match_forbidden_obs(obj, memory)
    if obj["kind"] == "min_revisits":
        return _match_min_revisits(obj, memory)
    raise ValueError(f"unknown object kind: {obj['kind']!r}")


def _match_transition(obj: dict[str, Any], memory: MemoryGraph) -> dict[str, Any]:
    """Count (obs_in, act, obs_out) triples in observed-walk order."""
    triples = _walk_obs_act_obs(memory)
    matches = 0
    obs_in_seen = 0
    correct = 0
    for prev_obs, act, next_obs in triples:
        if prev_obs == obj["obs_in"] and act == obj["act"]:
            obs_in_seen += 1
            if next_obs == obj["obs_out"]:
                correct += 1
                matches += 1
    return {"witnesses": matches, "preconditions": obs_in_seen, "correct": correct}


def _match_forbidden_obs(obj: dict[str, Any], memory: MemoryGraph) -> dict[str, Any]:
    """Witness fires iff the forbidden label never appears as an obs in the trajectory."""
    obs_labels = [n["label"] for n in memory.nodes if n["type"] == "obs"]
    forbidden_count = sum(1 for label in obs_labels if label == obj["label"])
    return {"witnesses": 1 if forbidden_count == 0 else 0, "forbidden_count": forbidden_count}


def _match_min_revisits(obj: dict[str, Any], memory: MemoryGraph) -> dict[str, Any]:
    """Witness fires iff at least one obs label appears >= 2 times, in at least `min` distinct labels."""
    counts = Counter(n["label"] for n in memory.nodes if n["type"] == "obs")
    revisited_labels = sum(1 for c in counts.values() if c >= 2)
    return {"witnesses": 1 if revisited_labels >= obj["min"] else 0, "revisited_labels": revisited_labels}


def _walk_obs_act_obs(memory: MemoryGraph) -> list[tuple[str, str, str]]:
    """Extract (prev_obs, act, next_obs) triples in step order from the standard memory shape."""
    nodes = {n["id"]: n for n in memory.nodes}
    obs_seq: list[str] = []
    act_seq: list[str] = []
    for node in memory.nodes:
        if node["type"] == "obs":
            obs_seq.append(node["label"])
        elif node["type"] == "act":
            act_seq.append(node["label"])
    triples: list[tuple[str, str, str]] = []
    prev_obs = "0"
    for i, act in enumerate(act_seq):
        if i < len(obs_seq):
            next_obs = obs_seq[i]
            triples.append((prev_obs, act, next_obs))
            prev_obs = next_obs
    return triples


def evaluate_object(obj: dict[str, Any], trajectories: list[MemoryGraph]) -> dict[str, Any]:
    """Aggregate witnesses across all trajectories; compute coverage, support, size, entropy."""
    per_trajectory = [match_object(obj, memory) for memory in trajectories]
    matched = [w for w in per_trajectory if w["witnesses"] >= 1]
    support = sum(w["witnesses"] for w in per_trajectory)
    coverage = len(matched) / len(trajectories) if trajectories else 0.0
    size = (support / len(matched)) if matched else 0.0

    entropy: float | None = None
    if obj["kind"] == "transition":
        preconditions = sum(w["preconditions"] for w in per_trajectory)
        correct = sum(w["correct"] for w in per_trajectory)
        if preconditions > 0:
            p = correct / preconditions
            entropy = _binary_entropy(p)

    return {
        "object": obj,
        "support": support,
        "coverage": coverage,
        "size": size,
        "entropy": entropy,
        "trajectories_matched": len(matched),
        "trajectories_total": len(trajectories),
    }


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def rank_objects(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by (entropy asc, support desc) so confident high-support objects come first."""
    return sorted(
        reports,
        key=lambda r: (
            r["entropy"] if r["entropy"] is not None else 1.0,
            -r["support"],
        ),
    )
