from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from action_function_demo import build_runtime, memory_nodes, move_control_pointer, run_one_step
from vis import visualize_glued_graph


OUT_DIR = Path(__file__).resolve().parent / "plots"


def function_node_by_label(graph: nx.DiGraph, label: str) -> int:
    matches = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == "func" and data.get("label") == label
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one function {label!r}, got {matches}")
    return matches[0]


def radius_plus_memory_view(graph: nx.DiGraph, function_id: int, radius: int = 2) -> nx.DiGraph:
    undirected = graph.to_undirected()
    distances = nx.single_source_shortest_path_length(undirected, function_id, cutoff=radius)
    selected = set(distances) | set(memory_nodes_from_graph(graph))
    subgraph = graph.subgraph(selected).copy()
    apply_square_layout(subgraph, focus=function_id)
    return subgraph


def memory_nodes_from_graph(graph: nx.DiGraph) -> list[int]:
    return [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") in {"act", "obs", "rew", "done"}
    ]


def transformation_view(graph: nx.DiGraph) -> nx.DiGraph:
    subgraph = graph.copy()
    apply_square_layout(subgraph)
    return subgraph


def apply_square_layout(graph: nx.DiGraph, focus: Any | None = None) -> None:
    type_columns = {
        "$S": 0,
        "action_option": 1,
        "pointer": 2,
        "$Ep": 3,
        "$Ea": 4,
        "func": 5,
        "act": 6,
        "obs": 7,
        "rew": 8,
        "done": 9,
        "done_status": 10,
        "memory_start": 6,
    }
    groups: dict[int, list[Any]] = {}
    for node, data in graph.nodes(data=True):
        column = type_columns.get(str(data.get("type")), 11)
        if node == focus:
            column = 5
        groups.setdefault(column, []).append(node)

    pos = {}
    for column, nodes in sorted(groups.items()):
        ordered = sorted(
            nodes,
            key=lambda node: (
                int(graph.nodes[node].get("step", -1)) if str(graph.nodes[node].get("step", "-1")).lstrip("-").isdigit() else -1,
                str(graph.nodes[node].get("type")),
                str(graph.nodes[node].get("label")),
                str(node),
            ),
        )
        count = max(len(ordered), 1)
        for index, node in enumerate(ordered):
            y = -index + (count - 1) / 2
            pos[node] = (float(column), float(y))
    nx.set_node_attributes(graph, pos, "pos")


def build_visual_runtime(steps: int = 4) -> dict[str, Any]:
    runtime = build_runtime()
    model = runtime["model"]
    control_pointer = int(runtime["control_pointer"])
    for _ in range(steps):
        run_one_step(runtime)
        move_control_pointer(model, control_pointer)
        move_control_pointer(model, control_pointer)
        move_control_pointer(model, control_pointer)
    return runtime


def write_manifest(paths: dict[str, Path], omitted_nodes: list[dict[str, Any]], graph: nx.DiGraph) -> Path:
    manifest = {
        "pictures": {name: str(path) for name, path in paths.items()},
        "omitted_nodes": omitted_nodes,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }
    path = OUT_DIR / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runtime = build_visual_runtime(steps=4)
    model = runtime["model"]
    graph = model.G_base

    function_specs = {
        "action_function_radius2_memory": "generate_next_action",
        "env_function_radius2_memory": "frozen_lake_step",
        "done_function_radius2_memory": "is_done",
    }
    paths: dict[str, Path] = {}
    covered_nodes = set()

    for picture_name, function_label in function_specs.items():
        function_id = function_node_by_label(graph, function_label)
        view = radius_plus_memory_view(graph, function_id, radius=2)
        covered_nodes.update(view.nodes())
        path = OUT_DIR / f"{picture_name}.png"
        visualize_glued_graph(view, path, title=picture_name.replace("_", " "), figsize=(18, 12))
        paths[picture_name] = path

    full_view = transformation_view(graph)
    covered_nodes.update(full_view.nodes())
    transform_path = OUT_DIR / "transformation_process_graph.png"
    visualize_glued_graph(full_view, transform_path, title="transformation process graph", figsize=(22, 14))
    paths["transformation_process_graph"] = transform_path

    omitted = sorted(set(graph.nodes()) - covered_nodes, key=str)
    omitted_nodes = [
        {"id": node, **dict(graph.nodes[node])}
        for node in omitted
    ]
    manifest_path = write_manifest(paths, omitted_nodes, graph)
    print(json.dumps({"paths": {k: str(v) for k, v in paths.items()}, "omitted_nodes": omitted_nodes, "manifest": str(manifest_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
