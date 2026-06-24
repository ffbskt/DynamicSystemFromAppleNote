"""Steps 3 and 4 end-to-end.

What this shows, in order:

1. Generate K trajectories (Step 1).
2. Extract all (prev_obs, act, next_obs) triples from those memories.
3. Try to find a direct path from `start_obs` to `goal_obs` (Step 3 search).
4. If not direct, try via a waypoint and explicitly compose the two halves
   (Step 3 compose, evidence preserved).
5. Materialise the resulting path as an ActionGraph (Step 4) and run it
   in the env. Report whether it reproduces the predicted obs sequence.
"""
from __future__ import annotations

import random
from typing import Any

from project_ds import (
    build_route_to_goal,
    build_route_via_composition,
    collect_triples,
    generate_x_loop_graph,
    insert_actions,
    random_object,
    run_action_graph,
    verify_route,
)


def steps_3_4_demo(
    *,
    n_trajectories: int = 10,
    steps_per_trajectory: int = 16,
    start_obs: str = "0",
    goal_obs: str = "5",
    waypoint_obs: str = "4",
    n_objects: int = 24,
    seed: int = 1,
) -> dict[str, Any]:
    rng = random.Random(seed)

    # Step 1: generate trajectories
    trajectories = []
    for _ in range(n_trajectories):
        x_graph = generate_x_loop_graph(
            random.Random(rng.randrange(2**32)),
            w_continue=0.85,
            w_stop=0.15,
            max_steps=6,
        )
        action_graph = insert_actions(x_graph, random.Random(rng.randrange(2**32)))
        memory, _ = run_action_graph(action_graph, steps=steps_per_trajectory)
        trajectories.append(memory)

    # Step 2 (recap): some objects in case we need them for bridging
    objects = [random_object(rng, trajectories) for _ in range(n_objects)]

    # Step 3a: direct search
    direct = build_route_to_goal(
        trajectories,
        start_obs=start_obs,
        goal_obs=goal_obs,
        transition_objects=objects,
    )

    # Step 3b: explicit composition via waypoint (always demonstrates compose, even if direct exists)
    composed = build_route_via_composition(
        trajectories,
        start_obs=start_obs,
        waypoint_obs=waypoint_obs,
        goal_obs=goal_obs,
    )

    # Step 4: verify either route by running in env
    verification: dict[str, Any] = {}
    if direct["action_graph"] is not None:
        verification["direct"] = verify_route(
            direct["action_graph"],
            expected_obs_seq=direct["path"]["obs_seq"],
        )
    if composed["action_graph"] is not None:
        verification["composed"] = verify_route(
            composed["action_graph"],
            expected_obs_seq=composed["path"]["obs_seq"],
        )

    return {
        "params": {
            "n_trajectories": n_trajectories,
            "steps_per_trajectory": steps_per_trajectory,
            "start_obs": start_obs,
            "goal_obs": goal_obs,
            "waypoint_obs": waypoint_obs,
            "seed": seed,
        },
        "triple_count": len(collect_triples(trajectories)),
        "direct": direct,
        "composed": composed,
        "verification": verification,
    }


def format_steps(path: dict[str, Any]) -> str:
    if path is None:
        return "(no path)"
    return " ".join(
        f"{step['from_obs']} -[a={step['act']}]-> {step['to_obs']}"
        for step in path["steps"]
    )


def print_demo(result: dict[str, Any]) -> None:
    p = result["params"]
    print(f"params: {p}")
    print(f"triple_count across trajectories: {result['triple_count']}")
    print()

    direct = result["direct"]
    print("=== Step 3a: direct search ===")
    print(f"  reason: {direct['reason']}  used_objects={direct['used_objects']}")
    if direct["path"]:
        print(f"  obs_seq : {direct['path']['obs_seq']}")
        print(f"  acts    : {direct['path']['acts']}")
        print(f"  steps   : {format_steps(direct['path'])}")
    print()

    composed = result["composed"]
    print("=== Step 3b: explicit composition via waypoint ===")
    print(f"  reason: {composed['reason']}")
    if composed.get("left"):
        print(f"  left  : {format_steps(composed['left'])}")
    if composed.get("right"):
        print(f"  right : {format_steps(composed['right'])}")
    if composed["path"]:
        print(f"  obs_seq : {composed['path']['obs_seq']}")
        print(f"  acts    : {composed['path']['acts']}")
        print(f"  join_obs: {composed['path']['evidence']['join_obs']}")
    print()

    if result["verification"]:
        print("=== Step 4: run built ActionGraph(s) in env ===")
        for tag, ver in result["verification"].items():
            print(f"  [{tag}] expected={ver['expected_obs_seq']}")
            print(f"          actual  ={ver['actual_obs_seq']}")
            print(f"          matched_prefix={ver['matched_prefix']}  reached_goal={ver['reached_goal']}")
    else:
        print("=== Step 4: nothing to run (no route built) ===")


if __name__ == "__main__":
    print_demo(steps_3_4_demo())
