"""Step 4: turn composed paths into runnable ActionGraphs.

A composed path (see `path_search`) carries `acts` in order. We materialise
a small linear ActionGraph from those acts where:

- each act becomes one `act_option` node (`c:0`, `c:1`, ...)
- successive acts are linked by N step edges with weight 1.0
- every node and edge carries `source_evidence` referring back to the path
  step it came from (memory / object / composition)

Running the resulting ActionGraph in the env should replay the path
(in the deterministic env we have today).
"""
from __future__ import annotations

import random
from typing import Any

from .action_runtime import ActionGraph, MemoryGraph, run_action_graph
from .path_search import (
    collect_triples,
    compose_paths,
    find_path,
    transitions_to_triples,
)


def path_to_action_graph(
    path: dict[str, Any], *, rng: random.Random | None = None
) -> ActionGraph:
    """Linear ActionGraph that replays the acts of a composed path."""
    rng = rng or random.Random(0)
    nodes = []
    edges = []
    for index, step in enumerate(path["steps"]):
        nodes.append(
            {
                "id": f"c:{index}",
                "label": str(step["act"]),
                "type": "act_option",
                "source_evidence": step["source"],
                "from_obs": step["from_obs"],
                "to_obs": step["to_obs"],
            }
        )
    for index in range(len(nodes) - 1):
        edges.append(
            {
                "from": f"c:{index}",
                "to": f"c:{index + 1}",
                "type": "N",
                "weight": 1.0,
                "role": "compose_step",
                "source_evidence": ("compose", index, index + 1),
            }
        )
    return ActionGraph(nodes=nodes, edges=edges, pointer=None, rng=rng)


def build_route_to_goal(
    memories: list[MemoryGraph],
    *,
    start_obs: str,
    goal_obs: str,
    transition_objects: list[dict[str, Any]] | None = None,
    max_length: int = 32,
) -> dict[str, Any]:
    """Search memories (and optional transition objects) for a path; build an ActionGraph.

    Returns:
        {
            "path": <Path dict or None>,
            "action_graph": <ActionGraph or None>,
            "used_objects": bool,    # True iff at least one object-sourced step
            "reason": "..."          # short human-readable status
        }
    """
    memory_triples = collect_triples(memories)
    path = find_path(memory_triples, start_obs, goal_obs, max_length=max_length)
    used_objects = False
    if path is None and transition_objects:
        with_objects = memory_triples + transitions_to_triples(transition_objects)
        path = find_path(with_objects, start_obs, goal_obs, max_length=max_length)
        if path is not None:
            used_objects = any(
                step["source"][0] == "object" for step in path["steps"]
            )
    if path is None:
        return {
            "path": None,
            "action_graph": None,
            "used_objects": False,
            "reason": "no_route_found",
        }
    return {
        "path": path,
        "action_graph": path_to_action_graph(path),
        "used_objects": used_objects,
        "reason": "route_built",
    }


def build_route_via_composition(
    memories: list[MemoryGraph],
    *,
    start_obs: str,
    waypoint_obs: str,
    goal_obs: str,
    max_length: int = 16,
) -> dict[str, Any]:
    """Compose two memory sub-paths (`start -> waypoint` and `waypoint -> goal`).

    Useful when no direct `start -> goal` exists but two halves do, and we
    want to demonstrate composition explicitly preserving evidence.
    """
    triples = collect_triples(memories)
    left = find_path(triples, start_obs, waypoint_obs, max_length=max_length)
    right = find_path(triples, waypoint_obs, goal_obs, max_length=max_length)
    if left is None or right is None:
        return {
            "path": None,
            "action_graph": None,
            "left": left,
            "right": right,
            "reason": "missing_subpath",
        }
    path = compose_paths(left, right)
    return {
        "path": path,
        "action_graph": path_to_action_graph(path),
        "left": left,
        "right": right,
        "reason": "composed",
    }


def verify_route(
    action_graph: ActionGraph,
    *,
    expected_obs_seq: list[str],
) -> dict[str, Any]:
    """Run the action graph; report whether the observed sequence matches expected."""
    memory_graph, _elapsed = run_action_graph(action_graph, steps=len(action_graph.nodes))
    actual_obs_seq = [n["label"] for n in memory_graph.nodes if n["type"] == "obs"]
    matched_prefix = 0
    for actual, expected in zip(actual_obs_seq, expected_obs_seq[1:]):
        if actual == expected:
            matched_prefix += 1
        else:
            break
    reached_goal = bool(actual_obs_seq and actual_obs_seq[-1] == expected_obs_seq[-1])
    return {
        "actual_obs_seq": actual_obs_seq,
        "expected_obs_seq": expected_obs_seq,
        "matched_prefix": matched_prefix,
        "reached_goal": reached_goal,
        "memory_graph": memory_graph,
    }
