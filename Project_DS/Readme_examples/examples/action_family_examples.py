from __future__ import annotations

import random
from typing import Any

from project_ds import edge_label_list, generate_x_loop_graph, insert_actions, run_action_graph


def x_loop_family_example(seed: int = 0) -> dict[str, Any]:
    """Create one `$X<>` family graph and return a compact edge example."""
    x_graph = generate_x_loop_graph(random.Random(seed), w_continue=1.0, w_stop=0.0, max_steps=3)
    return {"x_graph": x_graph, "edges": edge_label_list(x_graph)}


def inserted_action_family_example(seed: int = 0) -> dict[str, Any]:
    """Replace every `$X` in a family graph with one action option."""
    x_graph = generate_x_loop_graph(random.Random(seed), w_continue=1.0, w_stop=0.0, max_steps=3)
    action_graph = insert_actions(x_graph, random.Random(seed + 1))
    return {
        "x_graph": x_graph,
        "action_graph": action_graph,
        "edges": edge_label_list(action_graph.to_dict()),
        "actions": [node["label"] for node in action_graph.nodes],
    }


def action_family_run_example(seed: int = 0, steps: int = 5) -> dict[str, Any]:
    """Run an inserted action family through the env into standard memory."""
    action_example = inserted_action_family_example(seed)
    memory_graph, elapsed = run_action_graph(action_example["action_graph"], steps=steps)
    return {
        **action_example,
        "memory_graph": memory_graph,
        "summary": memory_graph.summary(),
        "elapsed": elapsed,
        "memory_edges": [
            (edge["from"], edge["role"], edge["to"])
            for edge in memory_graph.edges
        ],
    }
