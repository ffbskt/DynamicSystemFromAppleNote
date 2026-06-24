from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from collorizing.run import ActionGraph, MemoryGraph, env_step, get_next_action


ACTIONS = (0, 1, 2, 3)
ACTION_NAMES = {"0": "L", "1": "Down", "2": "R", "3": "U"}


def generate_x_loop_graph(
    rng: random.Random,
    *,
    min_nodes: int = 3,
    max_nodes: int = 5,
    extra_edge_probability: float = 0.35,
) -> dict[str, Any]:
    """Create a small cyclic `$X<>` template before action labels are known."""
    node_count = rng.randint(min_nodes, max_nodes)
    nodes = [{"id": f"x:{index}", "label": "$X", "type": "$X"} for index in range(node_count)]
    edges = []

    # Ring edges make every generated graph cyclic and ensure every node has a next move.
    for index, source in enumerate(nodes):
        target = nodes[(index + 1) % node_count]
        edges.append(_edge(source["id"], target["id"], rng, role="cycle"))

    for source in nodes:
        for target in nodes:
            if source["id"] == target["id"]:
                if rng.random() < extra_edge_probability / 2:
                    edges.append(_edge(source["id"], target["id"], rng, role="self_loop"))
                continue
            if any(edge["from"] == source["id"] and edge["to"] == target["id"] for edge in edges):
                continue
            if rng.random() < extra_edge_probability:
                edges.append(_edge(source["id"], target["id"], rng, role="extra"))
    return {"nodes": nodes, "edges": edges, "pointer": None}


def insert_actions(
    x_graph: dict[str, Any],
    rng: random.Random,
    *,
    actions: tuple[int, ...] = ACTIONS,
) -> ActionGraph:
    """Replace each `$X` template node with one concrete action option."""
    id_map = {node["id"]: f"a:{index}" for index, node in enumerate(x_graph["nodes"])}
    nodes = []
    for node in x_graph["nodes"]:
        action = rng.choice(actions)
        nodes.append(
            {
                "id": id_map[node["id"]],
                "label": str(action),
                "type": "act_option",
                "template_id": node["id"],
            }
        )
    edges = [
        {
            "from": id_map[edge["from"]],
            "to": id_map[edge["to"]],
            "type": edge.get("type", "N"),
            "weight": float(edge.get("weight", 1.0)),
            "template_from": edge["from"],
            "template_to": edge["to"],
            "role": edge.get("role"),
        }
        for edge in x_graph["edges"]
    ]
    return ActionGraph(nodes=nodes, edges=edges, pointer=None, rng=random.Random(rng.randrange(2**32)))


def add_next_action_standard(memory_graph: MemoryGraph, action_node: dict[str, Any]) -> dict[str, Any]:
    """Append an action node to memory and connect it from the previous obs."""
    memory_action = memory_graph.add_node(
        action_node["label"],
        "act",
        game=memory_graph.game,
        step=memory_graph.step,
        source_option_id=action_node.get("source_option_id"),
    )
    if memory_graph.last_event_end_id is not None:
        memory_graph.add_edge(memory_graph.last_event_end_id, memory_action["id"], "N", role="next_action")
    memory_graph.last_action_id = memory_action["id"]
    return memory_action


def add_next_event_standard(memory_graph: MemoryGraph, env_output: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Append `obs -> rew -> done` below the latest action in standard shape."""
    if memory_graph.last_action_id is None:
        raise ValueError("add_next_event_standard requires an action already added to memory")

    obs_data, rew_data, done_data = env_output["nodes"]
    obs_node = memory_graph.add_node(obs_data["label"], obs_data["type"], game=obs_data["game"], step=obs_data["step"])
    rew_node = memory_graph.add_node(rew_data["label"], rew_data["type"], game=rew_data["game"], step=rew_data["step"])
    done_node = memory_graph.add_node(done_data["label"], done_data["type"], game=done_data["game"], step=done_data["step"])

    memory_graph.add_edge(memory_graph.last_action_id, obs_node["id"], "N", role="act_obs")
    memory_graph.add_edge(obs_node["id"], rew_node["id"], "N", role="obs_rew")
    memory_graph.add_edge(rew_node["id"], done_node["id"], "N", role="rew_done")

    memory_graph.current_obs = int(obs_node["label"])
    memory_graph.previous_done = done_node["label"] == "True"
    memory_graph.last_event_end_id = obs_node["id"]
    memory_graph.step += 1
    return {"obs": obs_node, "rew": rew_node, "done": done_node}


def run_action_graph(action_graph: ActionGraph, *, steps: int = 20) -> tuple[MemoryGraph, float]:
    """Walk an action graph through the env and return the resulting memory."""
    memory_graph = MemoryGraph()
    start = time.perf_counter()
    for _ in range(steps):
        action = get_next_action(action_graph)
        add_next_action_standard(memory_graph, action)
        output = env_step(memory_graph)
        add_next_event_standard(memory_graph, output)
    return memory_graph, time.perf_counter() - start


def save_run_json(
    path: Path,
    *,
    x_graph: dict[str, Any],
    action_graph: ActionGraph,
    memory_graph: MemoryGraph,
    elapsed: float,
) -> None:
    """Save one generated template, its action graph, and produced memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        **memory_graph.summary(),
        "elapsed_seconds": elapsed,
        "steps_per_second": memory_graph.step / elapsed if elapsed else 0.0,
    }
    data = {
        "x_graph": x_graph,
        "action_graph": action_graph.to_dict(),
        "memory_graph": memory_graph.to_dict(),
        "summary": summary,
    }
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def run_batch(
    *,
    count: int = 20,
    steps: int = 20,
    seed: int = 0,
    output_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate many action graphs, run each, and write `run_*.json` files."""
    output_dir = Path(__file__).resolve().parent / "last_batch" if output_dir is None else output_dir
    rng = random.Random(seed)
    results = []
    for index in range(count):
        x_graph = generate_x_loop_graph(rng)
        action_graph = insert_actions(x_graph, rng)
        memory_graph, elapsed = run_action_graph(action_graph, steps=steps)
        output_path = output_dir / f"run_{index:02d}.json"
        save_run_json(
            output_path,
            x_graph=x_graph,
            action_graph=action_graph,
            memory_graph=memory_graph,
            elapsed=elapsed,
        )
        results.append(
            {
                "id": index,
                "path": str(output_path),
                "x_edges": edge_label_list(x_graph),
                "action_edges": edge_label_list(action_graph.to_dict()),
                "summary": memory_graph.summary(),
            }
        )
    manifest = {
        "count": count,
        "steps": steps,
        "seed": seed,
        "runs": results,
        "example": results[0] if results else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return results


def batch_summary_table(batch_dir: str | Path) -> list[dict[str, Any]]:
    """Return a compact table for generated action graphs and env coverage."""
    rows = []
    for path in sorted(Path(batch_dir).glob("run_*.json")):
        run_data = json.loads(path.read_text(encoding="utf-8"))
        action_graph = run_data["action_graph"]
        summary = run_data["summary"]
        open_states = [str(state) for state in summary.get("open_states", [])]
        rows.append(
            {
                "Run": path.stem,
                "Act graph N/E": f'{len(action_graph["nodes"])}/{len(action_graph["edges"])}',
                "Actions in graph": ", ".join(_action_names(_graph_action_labels(action_graph))),
                "Game action counts": _action_counts_text(summary.get("action_counts", {})),
                "Steps": int(summary.get("events", 0)),
                "New obs (# / ids)": f'{summary.get("open_state_count", 0)} / {", ".join(open_states)}',
            }
        )
    return rows


def edge_label_list(graph: dict[str, Any]) -> list[str]:
    """Format graph edges with endpoint labels for quick inspection."""
    labels = {node["id"]: node["label"] for node in graph["nodes"]}
    return [
        f'{edge["from"]}({labels[edge["from"]]}) -> {edge["to"]}({labels[edge["to"]]})'
        for edge in graph["edges"]
    ]


def _graph_action_labels(graph: dict[str, Any]) -> list[str]:
    return _sorted_labels({str(node["label"]) for node in graph["nodes"] if str(node.get("type", "")).startswith("act")})


def _action_names(labels: list[str]) -> list[str]:
    return [ACTION_NAMES.get(label, label) for label in labels]


def _action_counts_text(counts: dict[str, Any]) -> str:
    return ", ".join(f"{ACTION_NAMES.get(label, label)}={counts[label]}" for label in _sorted_labels(counts))


def _sorted_labels(labels: Any) -> list[str]:
    return sorted((str(label) for label in labels), key=lambda label: (not label.lstrip("-").isdigit(), int(label) if label.lstrip("-").isdigit() else label))


def _edge(source: str, target: str, rng: random.Random, *, role: str) -> dict[str, Any]:
    return {"from": source, "to": target, "type": "N", "weight": round(rng.uniform(0.05, 1.0), 6), "role": role}


def main() -> None:
    results = run_batch()
    print(json.dumps({"count": len(results), "example": results[0]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
