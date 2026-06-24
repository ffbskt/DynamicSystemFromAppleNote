"""Step 3: search and compose paths over memory and equality objects.

A `Path` here is a small dict with explicit evidence:

```
{
    "obs_seq":  ["0", "4", "5", ...],          # ordered obs labels visited
    "acts":     ["1", "2", ...],                # acts taken between successive obs
    "steps":    [{"from_obs", "act", "to_obs", "source"}, ...],
    "evidence": [...],                          # composition sources (memory ids,
                                                # object ids) preserved per step
}
```

`source` on each step is one of:
- `("memory", trajectory_index, step_index)` — observed in some trajectory
- `("object", object_id)`                    — provided by a transition object
- `("compose", left_path_id, right_path_id)` — synthesised step (rare)
"""
from __future__ import annotations

from typing import Any, Iterable

from .action_runtime import MemoryGraph


def extract_triples(
    memory: MemoryGraph, *, trajectory_index: int = 0
) -> list[dict[str, Any]]:
    """Pull (prev_obs, act, next_obs) steps out of a standard memory graph."""
    obs_seq = [n["label"] for n in memory.nodes if n["type"] == "obs"]
    act_seq = [n["label"] for n in memory.nodes if n["type"] == "act"]
    steps: list[dict[str, Any]] = []
    prev_obs = "0"
    for i, act in enumerate(act_seq):
        if i >= len(obs_seq):
            break
        next_obs = obs_seq[i]
        steps.append(
            {
                "from_obs": prev_obs,
                "act": act,
                "to_obs": next_obs,
                "source": ("memory", trajectory_index, i),
            }
        )
        prev_obs = next_obs
    return steps


def collect_triples(memories: Iterable[MemoryGraph]) -> list[dict[str, Any]]:
    """Collect triples from many trajectories, each tagged with its index."""
    out: list[dict[str, Any]] = []
    for index, memory in enumerate(memories):
        out.extend(extract_triples(memory, trajectory_index=index))
    return out


def transitions_to_triples(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Treat `transition`-kind objects as one-step paths the searcher can use."""
    out: list[dict[str, Any]] = []
    for index, obj in enumerate(objects):
        if obj.get("kind") != "transition":
            continue
        out.append(
            {
                "from_obs": obj["obs_in"],
                "act": obj["act"],
                "to_obs": obj["obs_out"],
                "source": ("object", index),
            }
        )
    return out


def find_path(
    triples: list[dict[str, Any]],
    start_obs: str,
    end_obs: str,
    *,
    max_length: int = 32,
) -> dict[str, Any] | None:
    """BFS from `start_obs` to `end_obs` over the directed graph of triples.

    Returns a Path dict (see module docstring) or None if no route within
    `max_length` steps.
    """
    if start_obs == end_obs:
        return _path_from_steps([], start_obs)

    by_from: dict[str, list[dict[str, Any]]] = {}
    for triple in triples:
        by_from.setdefault(triple["from_obs"], []).append(triple)

    parent: dict[str, tuple[str, dict[str, Any]]] = {}
    queue: list[tuple[str, int]] = [(start_obs, 0)]
    visited: set[str] = {start_obs}

    while queue:
        current, depth = queue.pop(0)
        if depth >= max_length:
            continue
        for triple in by_from.get(current, []):
            nxt = triple["to_obs"]
            if nxt in visited:
                continue
            visited.add(nxt)
            parent[nxt] = (current, triple)
            if nxt == end_obs:
                return _reconstruct_path(parent, start_obs, end_obs)
            queue.append((nxt, depth + 1))

    return None


def compose_paths(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Concatenate two paths at a shared join obs; preserve evidence."""
    if not left["obs_seq"] or not right["obs_seq"]:
        raise ValueError("cannot compose empty paths")
    if left["obs_seq"][-1] != right["obs_seq"][0]:
        raise ValueError(
            f"join mismatch: left ends at {left['obs_seq'][-1]!r}, "
            f"right starts at {right['obs_seq'][0]!r}"
        )

    steps = list(left["steps"]) + list(right["steps"])
    obs_seq = list(left["obs_seq"]) + list(right["obs_seq"])[1:]
    acts = list(left["acts"]) + list(right["acts"])
    evidence = {
        "composition": "concat",
        "join_obs": left["obs_seq"][-1],
        "left_evidence": left.get("evidence"),
        "right_evidence": right.get("evidence"),
    }
    return {
        "obs_seq": obs_seq,
        "acts": acts,
        "steps": steps,
        "evidence": evidence,
    }


def _path_from_steps(
    steps: list[dict[str, Any]], start_obs: str
) -> dict[str, Any]:
    if not steps:
        return {
            "obs_seq": [start_obs],
            "acts": [],
            "steps": [],
            "evidence": {"composition": "empty"},
        }
    obs_seq = [steps[0]["from_obs"]] + [s["to_obs"] for s in steps]
    acts = [s["act"] for s in steps]
    return {
        "obs_seq": obs_seq,
        "acts": acts,
        "steps": steps,
        "evidence": {
            "composition": "bfs",
            "sources": [s["source"] for s in steps],
        },
    }


def _reconstruct_path(
    parent: dict[str, tuple[str, dict[str, Any]]],
    start_obs: str,
    end_obs: str,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    current = end_obs
    while current != start_obs:
        prev, triple = parent[current]
        steps.append(triple)
        current = prev
    steps.reverse()
    return _path_from_steps(steps, start_obs)
