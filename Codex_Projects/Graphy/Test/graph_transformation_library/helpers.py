from __future__ import annotations

from pathlib import Path
import importlib
import pkgutil
import sys
from types import ModuleType
from typing import Any, Callable

import networkx as nx

GRAPHY_ROOT = Path(__file__).resolve().parents[2]
if str(GRAPHY_ROOT) not in sys.path:
    sys.path.insert(0, str(GRAPHY_ROOT))

from matcher import multi_wildcard_matcher
from model import Model
from searcher import find_pattern
from aggregation import glue_patterns
from transformation import add_transform, apply_transformation
from vis import visualize_transformation_neighborhood


GraphFactory = Callable[[], nx.DiGraph]
ModelFactory = Callable[[], Model]


def make_label_sequence_model(labels: list[str]) -> Model:
    model = Model()
    nodes = [model.add_node(label=label, type="node") for label in labels]
    model.G_base.add_edges_from(
        (source, target, {"type": "N"})
        for source, target in zip(nodes, nodes[1:])
    )
    model.G_current = model.G_base.copy()
    return model


def graph_from_data(data: dict[str, list[tuple]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(data["nodes"])
    graph.add_edges_from(data["edges"])
    return graph


def graph_data(graph: nx.DiGraph) -> dict[str, list[tuple]]:
    node_map = {node: index for index, node in enumerate(graph.nodes)}
    return {
        "nodes": [(node_map[node], dict(data)) for node, data in graph.nodes(data=True)],
        "edges": [
            (node_map[source], node_map[target], dict(data))
            for source, target, data in graph.edges(data=True)
        ],
    }


def _node_data_without_pos(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key != "pos"}


def graphs_equal(actual: nx.DiGraph, expected: nx.DiGraph) -> bool:
    return nx.is_isomorphic(
        actual,
        expected,
        node_match=lambda left, right: _node_data_without_pos(left) == _node_data_without_pos(right),
        edge_match=lambda left, right: left == right,
    )


def assert_graph_equal(name: str, actual: nx.DiGraph, expected: nx.DiGraph) -> None:
    if not graphs_equal(actual, expected):
        raise AssertionError(
            f"{name} mismatch\nactual={graph_data(actual)}\nexpected={graph_data(expected)}"
        )


def build_full_transformation_model(
    initial_model: ModelFactory,
    pattern_graph: GraphFactory,
    transform_graph: GraphFactory,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]],
) -> tuple[Model, int, int]:
    model = initial_model()
    pattern = pattern_graph()
    matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)
    transform_aggregation_id = add_transform(
        model,
        transform_graph(),
        pattern_id,
        pattern_to_transform=pattern_to_transform,
    )
    return model, pattern_id, transform_aggregation_id


def build_final_transformation_model(
    initial_model: ModelFactory,
    pattern_graph: GraphFactory,
    transform_graph: GraphFactory,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]],
) -> Model:
    model, pattern_id, transform_aggregation_id = build_full_transformation_model(
        initial_model,
        pattern_graph,
        transform_graph,
        pattern_to_transform,
    )
    apply_transformation(model, transform_aggregation_id, pattern_id)
    return model


def check_example_module(example: ModuleType) -> None:
    initial = example.initial_model()
    assert_graph_equal(
        f"{example.NAME} initial",
        initial.G_base,
        graph_from_data(example.INITIAL_GRAPH),
    )

    full_model, _, _ = build_full_transformation_model(
        example.initial_model,
        example.pattern_graph,
        example.transform_graph,
        example.PATTERN_TO_TRANSFORM,
    )
    assert_graph_equal(
        f"{example.NAME} full transformation",
        full_model.G_base,
        graph_from_data(example.FULL_TRANSFORMATION_GRAPH),
    )

    final_model = build_final_transformation_model(
        example.initial_model,
        example.pattern_graph,
        example.transform_graph,
        example.PATTERN_TO_TRANSFORM,
    )
    assert_graph_equal(
        f"{example.NAME} final",
        final_model.G_base,
        graph_from_data(example.FINAL_RESULT_GRAPH),
    )


def save_final_png(example: ModuleType) -> Path:
    final_model = build_final_transformation_model(
        example.initial_model,
        example.pattern_graph,
        example.transform_graph,
        example.PATTERN_TO_TRANSFORM,
    )
    etr_id = _single_node_by_type(final_model.G_base, "$Etr")
    output_path = Path(__file__).resolve().parent / f"{example.NAME}_final.png"
    return visualize_transformation_neighborhood(
        final_model.G_base,
        etr_id,
        output_path,
        title=f"{example.NAME} final",
    )


def _single_node_by_type(graph: nx.DiGraph, node_type: str) -> Any:
    nodes = [
        node
        for node, data in graph.nodes(data=True)
        if data.get("type") == node_type
    ]
    if len(nodes) != 1:
        raise ValueError(f"Expected one {node_type} node, got {len(nodes)}")
    return nodes[0]


def iter_example_modules() -> list[ModuleType]:
    package_name = __package__
    package_path = Path(__file__).resolve().parent
    modules = []
    for module_info in pkgutil.iter_modules([str(package_path)]):
        if module_info.name.startswith("_") or module_info.name == "helpers":
            continue
        modules.append(importlib.import_module(f"{package_name}.{module_info.name}"))
    return modules
