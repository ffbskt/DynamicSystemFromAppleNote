from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import networkx as nx

from .flexible_search import (
    WILDCARD,
    _linear_pattern_nodes,
    _loop_spec,
)


@dataclass(frozen=True)
class GeneratedGraph:
    graph: nx.MultiDiGraph
    mapping: dict[Any, tuple[Any, ...]]
    path: tuple[Any, ...]


@dataclass(frozen=True)
class GenerationCount:
    count: int
    min_nodes: int
    max_nodes: int


def count_all_generations(
    pattern: nx.DiGraph,
    *,
    window: int = 100,
    min_loop_nodes: int = 1,
    max_limit: int = 2000,
) -> GenerationCount:
    counts = _loop_count_ranges(pattern, window=window, min_loop_nodes=min_loop_nodes)
    total = 1
    min_nodes = len(_linear_pattern_nodes(pattern))
    max_nodes = len(_linear_pattern_nodes(pattern))
    for min_count, max_count in counts:
        options = max_count - min_count + 1
        if options < 0:
            return GenerationCount(0, min_nodes, max_nodes)
        total *= options
        min_nodes += min_count - 1
        max_nodes += max_count - 1
        if total > max_limit:
            raise ValueError(f"all generation has more than max_limit={max_limit} variants")
    return GenerationCount(total, min_nodes, max_nodes)


def generate_all(
    pattern: nx.DiGraph,
    *,
    window: int = 100,
    min_loop_nodes: int = 1,
    max_limit: int = 2000,
) -> list[GeneratedGraph]:
    count_all_generations(pattern, window=window, min_loop_nodes=min_loop_nodes, max_limit=max_limit)
    pattern_nodes = _linear_pattern_nodes(pattern)
    loop_ranges = _loop_count_ranges(pattern, window=window, min_loop_nodes=min_loop_nodes)
    loop_nodes = [node for node in pattern_nodes if _loop_spec(pattern, node) is not None]
    counts_by_node = {
        loop_node: list(range(min_count, max_count + 1))
        for loop_node, (min_count, max_count) in zip(loop_nodes, loop_ranges)
    }
    generated = []
    for index, expanded in enumerate(_expand_pattern_nodes(pattern_nodes, counts_by_node)):
        generated.append(_build_generated_path_graph(pattern, expanded, generation_index=index))
    return generated


def generate_random(
    pattern: nx.DiGraph,
    *,
    samples: int = 5,
    node_min: int = 10,
    node_max: int = 20,
    seed: int = 0,
    branch_probability: float = 0.25,
) -> list[GeneratedGraph]:
    rng = random.Random(seed)
    pattern_nodes = _linear_pattern_nodes(pattern)
    loop_nodes = [node for node in pattern_nodes if _loop_spec(pattern, node) is not None]
    if not loop_nodes:
        return [_build_generated_path_graph(pattern, pattern_nodes, generation_index=index) for index in range(samples)]

    loop_node = loop_nodes[0]
    outputs = []
    for index in range(samples):
        total_nodes = rng.randint(node_min, node_max)
        loop_count = max(1, total_nodes - (len(pattern_nodes) - 1))
        expanded = []
        for pattern_node in pattern_nodes:
            if pattern_node == loop_node:
                expanded.extend([pattern_node] * loop_count)
            else:
                expanded.append(pattern_node)
        generated = _build_generated_path_graph(pattern, expanded, generation_index=index)
        _add_random_edges(pattern, generated.graph, generated.path, rng, branch_probability)
        outputs.append(generated)
    return outputs


def _loop_count_ranges(pattern: nx.DiGraph, *, window: int, min_loop_nodes: int) -> list[tuple[int, int]]:
    pattern_nodes = _linear_pattern_nodes(pattern)
    base_nodes = len(pattern_nodes)
    ranges = []
    for pattern_node in pattern_nodes:
        spec = _loop_spec(pattern, pattern_node)
        if spec is None:
            continue
        min_count = max(min_loop_nodes, spec.min_count)
        if spec.max_count is None:
            max_count = window - (base_nodes - 1)
        else:
            max_count = min(spec.max_count, window - (base_nodes - 1))
        ranges.append((min_count, max_count))
    return ranges


def _expand_pattern_nodes(
    pattern_nodes: list[Any],
    counts_by_node: dict[Any, list[int]],
) -> list[list[Any]]:
    expanded: list[list[Any]] = [[]]
    for pattern_node in pattern_nodes:
        counts = counts_by_node.get(pattern_node)
        if counts is None:
            for item in expanded:
                item.append(pattern_node)
            continue
        next_expanded = []
        for count in counts:
            for item in expanded:
                next_expanded.append([*item, *([pattern_node] * count)])
        expanded = next_expanded
    return expanded


def _build_generated_path_graph(
    pattern: nx.DiGraph,
    expanded_pattern_nodes: list[Any],
    *,
    generation_index: int,
) -> GeneratedGraph:
    graph = nx.MultiDiGraph()
    pattern_copy = {}
    for pattern_node in dict.fromkeys(expanded_pattern_nodes):
        pattern_id = f"p:{generation_index}:{pattern_node}"
        pattern_copy[pattern_node] = pattern_id
        graph.add_node(pattern_id, **dict(pattern.nodes[pattern_node]), role="pattern")

    mapping: dict[Any, list[Any]] = {}
    path = []
    seen_loop_counts: dict[Any, int] = {}
    for index, pattern_node in enumerate(expanded_pattern_nodes):
        occurrence = seen_loop_counts.get(pattern_node, 0)
        seen_loop_counts[pattern_node] = occurrence + 1
        node_id = f"gen:{generation_index}:{index}"
        data = _generated_node_data(pattern.nodes[pattern_node], pattern_node, occurrence)
        graph.add_node(node_id, **data, role="generated")
        graph.add_edge(node_id, pattern_copy[pattern_node], type=f"Gp_{generation_index}", role="Gp")
        mapping.setdefault(pattern_node, []).append(node_id)
        path.append(node_id)

    for source, target in zip(path, path[1:]):
        graph.add_edge(source, target, type="N", role="generated")
    return GeneratedGraph(
        graph=graph,
        mapping={key: tuple(value) for key, value in mapping.items()},
        path=tuple(path),
    )


def _generated_node_data(pattern_data: dict[str, Any], pattern_node: Any, occurrence: int) -> dict[str, Any]:
    data = dict(pattern_data)
    if str(data.get("label")) == WILDCARD:
        data["label"] = f"$X{occurrence}"
    if str(data.get("type")) == WILDCARD:
        data["type"] = WILDCARD
    data["pattern_key"] = pattern_node
    return data


def _add_random_edges(
    pattern: nx.DiGraph,
    graph: nx.MultiDiGraph,
    path: tuple[Any, ...],
    rng: random.Random,
    branch_probability: float,
) -> None:
    for left_index, source in enumerate(path[:-2]):
        for target in path[left_index + 2 :]:
            if rng.random() < branch_probability:
                graph.add_edge(source, target, type="N", role="generated_random")

    for source_index, source in enumerate(path[1:], start=1):
        pattern_node = graph.nodes[source].get("pattern_key")
        if not _loop_enabled(pattern, pattern_node):
            continue
        for target in path[:source_index]:
            if rng.random() < branch_probability:
                graph.add_edge(source, target, type="N", role="generated_random_loop")


def _loop_enabled(pattern: nx.DiGraph, pattern_node: Any) -> bool:
    spec = _loop_spec(pattern, pattern_node)
    return spec is not None and spec.loop
