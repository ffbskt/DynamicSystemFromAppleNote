from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Any

import networkx as nx


LABELS = ("a", "b", "c", "d", "e", "f")
LOOP_LIMITS = ("all", "2", "3")
LOOP_FLAGS = ("True", "False")
LOOP_DIRECTIONS = ("children", "links", "parents")


def random_pattern_graph(
    rng: random.Random,
    *,
    min_nodes: int = 3,
    max_nodes: int = 6,
    extra_edge_probability: float = 0.35,
) -> nx.MultiDiGraph:
    node_count = rng.randint(min_nodes, max_nodes)
    graph = nx.MultiDiGraph()
    for index in range(node_count):
        graph.add_node(f"p{index}", label=rng.choice(LABELS), type="pattern")

    # Ring edges guarantee at least one directed cycle.
    for index in range(node_count):
        source = f"p{index}"
        target = f"p{(index + 1) % node_count}"
        graph.add_edge(source, target, type="N", weight=_weight(rng), role="cycle")

    for source in list(graph.nodes):
        for target in list(graph.nodes):
            if source == target:
                if rng.random() < extra_edge_probability / 2:
                    graph.add_edge(source, target, type="N", weight=_weight(rng), role="self_loop")
                continue
            if graph.has_edge(source, target):
                continue
            if rng.random() < extra_edge_probability:
                graph.add_edge(source, target, type="N", weight=_weight(rng), role="extra")
    _ensure_loop_edge(graph, rng)
    _add_loop_parameter_nodes(graph, rng)
    return graph


def generate_sample_graph(
    pattern: nx.MultiDiGraph,
    rng: random.Random,
    *,
    min_nodes: int = 3,
    max_nodes: int = 30,
) -> nx.MultiDiGraph:
    node_count = rng.randint(min_nodes, max_nodes)
    sample = nx.MultiDiGraph()
    current_pattern = rng.choice(_data_nodes(pattern))

    first = _add_sample_node(sample, 0, pattern, current_pattern)
    previous_sample = first
    for index in range(1, node_count):
        edge = _choose_weighted_edge(pattern, current_pattern, rng)
        current_pattern = edge["target"]
        current_sample = _add_sample_node(sample, index, pattern, current_pattern)
        sample.add_edge(
            previous_sample,
            current_sample,
            type="N",
            weight=edge["weight"],
            pattern_source=edge["source"],
            pattern_target=edge["target"],
            pattern_edge_key=edge["key"],
        )
        previous_sample = current_sample
    return sample


def build_library(
    *,
    count: int = 200,
    seed: int = 0,
    min_sample_nodes: int = 3,
    max_sample_nodes: int = 30,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    library = []
    for index in range(count):
        pattern = random_pattern_graph(rng)
        sample = generate_sample_graph(
            pattern,
            rng,
            min_nodes=min_sample_nodes,
            max_nodes=max_sample_nodes,
        )
        library.append(
            {
                "id": index,
                "pattern": graph_to_data(pattern),
                "sample": graph_to_data(sample),
            }
        )
    return library


def save_library(library: list[dict[str, Any]], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(library, handle)
    return output_path


def load_library(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def graph_to_data(graph: nx.MultiDiGraph) -> dict[str, Any]:
    return {
        "directed": True,
        "multigraph": True,
        "nodes": [(node, dict(data)) for node, data in graph.nodes(data=True)],
        "edges": [
            (source, target, key, dict(data))
            for source, target, key, data in graph.edges(keys=True, data=True)
        ],
    }


def graph_from_data(data: dict[str, Any]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_nodes_from((node, dict(attrs)) for node, attrs in data["nodes"])
    graph.add_edges_from(
        (source, target, key, dict(attrs))
        for source, target, key, attrs in data["edges"]
    )
    return graph


def _add_sample_node(
    graph: nx.MultiDiGraph,
    index: int,
    pattern: nx.MultiDiGraph,
    pattern_node: Any,
) -> str:
    node_id = f"m{index}"
    graph.add_node(
        node_id,
        label=pattern.nodes[pattern_node]["label"],
        type="memory",
        pattern_node=pattern_node,
    )
    return node_id


def _choose_weighted_edge(pattern: nx.MultiDiGraph, source: Any, rng: random.Random) -> dict[str, Any]:
    edges = [
        {"source": edge_source, "target": target, "key": key, "weight": float(data.get("weight", 1.0))}
        for edge_source, target, key, data in pattern.out_edges(source, keys=True, data=True)
        if not _is_meta_node(pattern, target)
    ]
    if not edges:
        raise ValueError(f"pattern node {source!r} has no outgoing edges")
    total = sum(edge["weight"] for edge in edges)
    point = rng.random() * total
    upto = 0.0
    for edge in edges:
        upto += edge["weight"]
        if point <= upto:
            return edge
    return edges[-1]


def _weight(rng: random.Random) -> float:
    return round(rng.uniform(0.05, 1.0), 6)


def _ensure_loop_edge(graph: nx.MultiDiGraph, rng: random.Random) -> None:
    data_nodes = _data_nodes(graph)
    if any(source == target for source, target, _ in graph.edges(keys=True)):
        return
    source = rng.choice(data_nodes)
    graph.add_edge(source, source, type="N", weight=_weight(rng), role="self_loop")


def _add_loop_parameter_nodes(graph: nx.MultiDiGraph, rng: random.Random) -> None:
    loop_edges = [
        (source, target, key, data)
        for source, target, key, data in graph.edges(keys=True, data=True)
        if source == target and not _is_meta_node(graph, source)
    ]
    for index, (source, _, _, data) in enumerate(loop_edges):
        edge_node = f"En_{source}_{index}"
        limit_node = f"{edge_node}_max"
        loop_node = f"{edge_node}_loop"
        direction_node = f"{edge_node}_direction"
        graph.add_node(edge_node, label="En", type="En")
        graph.add_node(limit_node, label=rng.choice(LOOP_LIMITS), type="max_num")
        graph.add_node(loop_node, label=rng.choice(LOOP_FLAGS), type="loop")
        graph.add_node(direction_node, label=rng.choice(LOOP_DIRECTIONS), type="connection_type")
        graph.add_edge(source, edge_node, type="N", weight=float(data.get("weight", 1.0)), role="loop_parameter")
        graph.add_edge(edge_node, source, type="N", role="loop_parameter")
        graph.add_edge(edge_node, limit_node, type="N", role="loop_parameter")
        graph.add_edge(edge_node, loop_node, type="N", role="loop_parameter")
        graph.add_edge(edge_node, direction_node, type="N", role="loop_parameter")


def _data_nodes(graph: nx.MultiDiGraph) -> list[Any]:
    return [node for node in graph.nodes if not _is_meta_node(graph, node)]


def _is_meta_node(graph: nx.MultiDiGraph, node: Any) -> bool:
    data = graph.nodes[node]
    return data.get("type") in {"En", "max_num", "connection_type", "loop", "$N", "count"}
