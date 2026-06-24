from __future__ import annotations

import random
from typing import Any

from project_ds import (
    evaluate_object,
    generate_x_loop_graph,
    insert_actions,
    random_object,
    rank_objects,
    run_action_graph,
)


def end_to_end_demo(
    *,
    n_trajectories: int = 5,
    n_objects: int = 12,
    steps_per_trajectory: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Full pipeline: PA -> SA -> EA -> equality objects -> stats."""
    rng = random.Random(seed)
    trajectories = []
    for index in range(n_trajectories):
        x_graph = generate_x_loop_graph(
            random.Random(rng.randrange(2**32)),
            w_continue=0.8,
            w_stop=0.2,
            max_steps=4,
        )
        action_graph = insert_actions(x_graph, random.Random(rng.randrange(2**32)))
        memory_graph, _ = run_action_graph(action_graph, steps=steps_per_trajectory)
        trajectories.append(memory_graph)

    objects = [random_object(rng, trajectories) for _ in range(n_objects)]
    reports = [evaluate_object(obj, trajectories) for obj in objects]
    ranked = rank_objects(reports)

    return {
        "n_trajectories": n_trajectories,
        "n_objects": n_objects,
        "steps_per_trajectory": steps_per_trajectory,
        "seed": seed,
        "trajectories_summary": [m.summary() for m in trajectories],
        "ranked_reports": ranked,
    }


def format_report(report: dict[str, Any]) -> str:
    obj = report["object"]
    entropy = f"{report['entropy']:.3f}" if report["entropy"] is not None else "  -  "
    return (
        f"kind={obj['kind']:<14} "
        f"support={report['support']:<3} "
        f"coverage={report['coverage']:.2f} "
        f"size={report['size']:.2f} "
        f"entropy={entropy} "
        f"obj={ {k: v for k, v in obj.items() if k != 'kind'} }"
    )


def print_demo(result: dict[str, Any]) -> None:
    print(f"trajectories={result['n_trajectories']} objects={result['n_objects']} "
          f"steps_per_trajectory={result['steps_per_trajectory']} seed={result['seed']}")
    print()
    print("=== trajectories summary ===")
    for i, s in enumerate(result["trajectories_summary"]):
        print(f"  t{i}: open_states={s['open_states']} terminals={s['terminal_count']} "
              f"reward={s['total_reward']:.1f} action_counts={s['action_counts']}")
    print()
    print("=== ranked equality objects (by entropy asc, support desc) ===")
    for r in result["ranked_reports"]:
        print(f"  {format_report(r)}")


if __name__ == "__main__":
    print_demo(end_to_end_demo())
