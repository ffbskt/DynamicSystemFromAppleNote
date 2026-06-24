from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx


CONNECTION_TYPES = ("children", "parents", "links")
MAX_NUM_OPTIONS: tuple[int | str, ...] = (0, 1, 2, "all", "<2", "=2", ">1")
LOOP_FLAGS = (True, False)


@dataclass(frozen=True)
class EnLoopOption:
    """Example-only En loop option object."""

    max_num: int | str = "all"
    connection_type: str = "children"
    loop: bool = True

    def __post_init__(self) -> None:
        if self.connection_type not in CONNECTION_TYPES:
            raise ValueError(f"unknown connection_type: {self.connection_type!r}")


@dataclass(frozen=True)
class LoopEvaluation:
    option: EnLoopOption
    candidates: tuple[str, ...]
    matches: tuple[str, ...]
    mistakes: tuple[str, ...]
    score: float


def all_loop_options() -> list[EnLoopOption]:
    """Return examples for every documented loop flag, max number, and direction."""
    return [
        EnLoopOption(max_num=max_num, connection_type=connection_type, loop=loop)
        for loop in LOOP_FLAGS
        for connection_type in CONNECTION_TYPES
        for max_num in MAX_NUM_OPTIONS
    ]


def build_en_loop_pattern(option: EnLoopOption, *, source: str = "$X", target: str = "$X1") -> nx.DiGraph:
    """Build a graph pattern that stores En options as parameter nodes."""
    graph = nx.DiGraph()
    graph.add_node(source, label=source, type="$X", wildcard=True)
    graph.add_node("En", label="En", type="En")
    graph.add_node(target, label=target, type="$X", wildcard=True)
    graph.add_node("max_num", label=str(option.max_num), type="max_num")
    graph.add_node("connection_type", label=option.connection_type, type="connection_type")
    graph.add_node("loop", label=str(option.loop), type="loop")

    graph.add_edge(source, "En", type="N")
    graph.add_edge("En", target, type="N")
    graph.add_edge("En", "max_num", type="N", role="max_num")
    graph.add_edge("En", "connection_type", type="N", role="connection_type")
    graph.add_edge("En", "loop", type="N", role="loop")
    return graph


def example_memory_graph() -> nx.DiGraph:
    """Small graph with children, parents, and cross links for En examples."""
    graph = nx.DiGraph()
    for node in ("a", "b", "c", "d", "p"):
        graph.add_node(node, label=node, type="node")
    graph.add_edge("a", "b", type="N")
    graph.add_edge("a", "c", type="N")
    graph.add_edge("a", "d", type="N")
    graph.add_edge("p", "a", type="N")
    return graph


def evaluate_en_loop(graph: nx.DiGraph, source: str, option: EnLoopOption) -> LoopEvaluation:
    """Execute the example En instruction against a source node."""
    candidates = _neighbors_by_connection_type(graph, source, option.connection_type)
    desired_count, count_mistakes = _desired_count(len(candidates), option.max_num)
    matches = tuple(candidates[:desired_count])
    mistakes = tuple(count_mistakes + candidates[desired_count:])

    if not option.loop and len(candidates) > 1:
        loop_mistakes = candidates[1:]
        mistakes = tuple(dict.fromkeys((*mistakes, *loop_mistakes)))
        matches = tuple(candidates[:1])

    score = 1.0 - 0.1 * len(mistakes)
    return LoopEvaluation(
        option=option,
        candidates=tuple(candidates),
        matches=matches,
        mistakes=mistakes,
        score=max(score, 0.0),
    )


def loop_family_example() -> dict[str, Any]:
    """Run the main En options against the example graph."""
    graph = example_memory_graph()
    options = [
        EnLoopOption(max_num="all", connection_type="children", loop=True),
        EnLoopOption(max_num=2, connection_type="children", loop=True),
        EnLoopOption(max_num="all", connection_type="parents", loop=True),
        EnLoopOption(max_num="all", connection_type="links", loop=False),
    ]
    return {
        "graph": graph,
        "evaluations": [evaluate_en_loop(graph, "a", option) for option in options],
        "patterns": [build_en_loop_pattern(option) for option in options],
    }


def _neighbors_by_connection_type(graph: nx.DiGraph, source: str, connection_type: str) -> list[str]:
    children = sorted(
        target
        for _, target, data in graph.out_edges(source, data=True)
        if data.get("type") == "N"
    )
    parents = sorted(
        parent
        for parent, _, data in graph.in_edges(source, data=True)
        if data.get("type") == "N"
    )
    if connection_type == "children":
        return children
    if connection_type == "parents":
        return parents
    if connection_type == "links":
        return sorted(dict.fromkeys([*parents, *children]))
    raise ValueError(f"unknown connection_type: {connection_type!r}")


def _desired_count(total: int, max_num: int | str) -> tuple[int, list[str]]:
    if isinstance(max_num, int):
        return min(total, max_num), []

    value = str(max_num)
    if value == "all":
        return total, []
    if value.isdigit():
        return min(total, int(value)), []
    if value.startswith("<"):
        limit = max(int(value[1:]) - 1, 0)
        mistakes = [f"excess:{total}>{limit}"] if total > limit else []
        return min(total, limit), mistakes
    if value.startswith("="):
        exact = int(value[1:])
        mistakes = [] if total == exact else [f"count:{total}!={exact}"]
        return min(total, exact), mistakes
    if value.startswith(">"):
        lower = int(value[1:]) + 1
        mistakes = [] if total >= lower else [f"missing:{total}<{lower}"]
        return total if total >= lower else 0, mistakes
    raise ValueError(f"unknown max_num: {max_num!r}")
