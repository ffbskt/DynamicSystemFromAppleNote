from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from example_graphs import make_ab_model
from matcher import WILDCARD, multi_wildcard_matcher
from model import Model
from searcher import find_pattern
from aggregation import aggregate_existing_nodes, get_all_parents_by_edge, get_subgraph_from_aggregation_id, glue_patterns
from vis import visualize_glued_graph


def node_pattern(*, label: str = WILDCARD, type: str = WILDCARD) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("n", label=label, type=type)
    return pattern


def constant_c_transform_graph() -> nx.DiGraph:
    transform = nx.DiGraph()
    transform.add_node("c", label="c", type="node")
    return transform


def wildcard_transform_graph() -> nx.DiGraph:
    transform = nx.DiGraph()
    transform.add_node("out", label=WILDCARD, type="node")
    return transform


def x1_x2_pattern() -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("x1", label="$X1", type="$X")
    pattern.add_node("x2", label="$X2", type="$X")
    pattern.add_edge("x1", "x2", type="N")
    return pattern


def x1_x2_transform_graph() -> nx.DiGraph:
    transform = nx.DiGraph()
    transform.add_node("x1", label="$X1", type="$X")
    transform.add_node("x2a", label="$X2", type="$X")
    transform.add_node("x2b", label="$X2", type="$X")
    transform.add_edge("x1", "x2a", type="N")
    transform.add_edge("x2a", "x2b", type="N")
    return transform


def make_label_sequence_model(labels: list[str]) -> Model:
    model = Model()
    nodes = [model.add_node(label=label, type="node") for label in labels]
    model.G_base.add_edges_from(
        (source, target, {"type": "N"})
        for source, target in zip(nodes, nodes[1:])
    )
    model.G_current = model.G_base.copy()
    return model


def add_transform(
    g_space: Model,
    transform_graph: nx.DiGraph,
    base_pattern_id: int,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]] | None = None,
) -> int:
    transform_node_map = g_space.add_graph(transform_graph)
    transform_aggregation_id = aggregate_existing_nodes(
        g_space,
        transform_node_map,
        aggregation_node={"label": "$Etr", "type": "$Etr"},
    )
    g_space.G_base.add_edge(base_pattern_id, transform_aggregation_id, type="Tr")

    if pattern_to_transform:
        items = pattern_to_transform.items() if isinstance(pattern_to_transform, dict) else pattern_to_transform
        for pattern_key, transform_key in items:
            g_space.G_base.add_edge(
                _resolve_node_key(pattern_key, g_space.NC.pattern2nodes[base_pattern_id]),
                _resolve_node_key(transform_key, transform_node_map, list(transform_graph.nodes)),
                type="Tr",
            )

    g_space.G_current = g_space.G_base.copy()
    return transform_aggregation_id


def _resolve_node_key(key: Any, copied_nodes: list[int], original_nodes: list[Any] | None = None) -> int:
    if isinstance(key, int):
        return copied_nodes[key]
    if original_nodes is not None and key in original_nodes:
        return copied_nodes[original_nodes.index(key)]
    if key in copied_nodes:
        return key
    raise KeyError(f"Cannot resolve node key {key!r}")


def apply_transformation(
    g_space: Model,
    transform_aggregation_id: int,
    base_pattern_id: int,
) -> nx.DiGraph:
    input_aggregation_ids = get_all_parents_by_edge(
        g_space.G_base,
        base_pattern_id,
        edge_type="T",
    )
    transform_nodes = [
        node
        for node in g_space.G_base.predecessors(transform_aggregation_id)
        if g_space.G_base.edges[node, transform_aggregation_id].get("type") == "T"
    ]

    for input_aggregation_id in input_aggregation_ids:
        output_nodes = materialize_transform_output(
            g_space,
            input_aggregation_id,
            transform_nodes,
        )
        output_aggregation_id = aggregate_existing_nodes(g_space, output_nodes)
        g_space.G_base.add_edge(transform_aggregation_id, output_aggregation_id, type="O")
        g_space.G_base.add_edge(input_aggregation_id, output_aggregation_id, type="Tr")

    g_space.G_current = g_space.G_base.copy()
    return g_space.G_base


def materialize_transform_output(
    g_space: Model,
    input_aggregation_id: int,
    transform_nodes: list[int],
) -> list[int]:
    graph = g_space.G_base
    matched_nodes_by_transform = {
        transform_node: matched_nodes_for_transform(g_space, input_aggregation_id, transform_node)
        for transform_node in transform_nodes
    }

    output_nodes = []
    transform_to_copy = {}
    for transform_node in transform_nodes:
        data = transform_output_data(
            graph.nodes[transform_node],
            [graph.nodes[node] for node in matched_nodes_by_transform[transform_node]],
        )
        copy_id = g_space.NC.add_new_node(data)
        graph.add_node(copy_id, **g_space.NC[copy_id])
        graph.add_edge(transform_node, copy_id, type="M")
        output_nodes.append(copy_id)
        transform_to_copy[transform_node] = copy_id

    for source, target, data in graph.subgraph(transform_nodes).edges(data=True):
        graph.add_edge(transform_to_copy[source], transform_to_copy[target], **dict(data))

    matched_to_outputs: dict[Any, list[Any]] = {}
    for transform_node, matched_nodes in matched_nodes_by_transform.items():
        for matched_node in matched_nodes:
            matched_to_outputs.setdefault(matched_node, []).append(transform_to_copy[transform_node])

    for matched_node, output_nodes_for_match in matched_to_outputs.items():
        for source, _, data in list(graph.in_edges(matched_node, data=True)):
            if data.get("type") in {"T", "Tr", "O", "F", "M"}:
                continue
            if source not in matched_to_outputs:
                for output_node in output_nodes_for_match:
                    graph.add_edge(source, output_node, **dict(data))

        for _, target, data in list(graph.out_edges(matched_node, data=True)):
            if data.get("type") in {"T", "Tr", "O", "F", "M"}:
                continue
            if target not in matched_to_outputs:
                for output_node in output_nodes_for_match:
                    graph.add_edge(output_node, target, **dict(data))

    return output_nodes


def matched_nodes_for_transform(
    g_space: Model,
    input_aggregation_id: int,
    transform_node: int,
) -> list[Any]:
    input_nodes = set(get_subgraph_from_aggregation_id(g_space.G_base, input_aggregation_id).nodes)
    matched_nodes = []
    for pattern_node in pattern_nodes_linked_to_transform(g_space, transform_node):
        for source in g_space.G_base.predecessors(pattern_node):
            if source in input_nodes and g_space.G_base.edges[source, pattern_node].get("type") == "M":
                matched_nodes.append(source)
    return matched_nodes


def transform_output_data(
    transform_data: dict[str, Any],
    matched_data_items: list[dict[str, Any]],
) -> dict[str, Any]:
    data = dict(transform_data)
    for matched_data in matched_data_items:
        for key, value in transform_data.items():
            if str(value).startswith(WILDCARD):
                data[key] = matched_data.get(key)
    return data


def pattern_nodes_linked_to_transform(g_space: Model, transform_node: int) -> list[int]:
    return [
        pattern_node
        for pattern_node in g_space.G_base.predecessors(transform_node)
        if g_space.G_base.edges[pattern_node, transform_node].get("type") == "Tr"
    ]


def graph_data(graph: nx.DiGraph) -> dict[str, list[tuple]]:
    node_map = {node: index for index, node in enumerate(graph.nodes)}
    return {
        "nodes": [(node_map[node], dict(data)) for node, data in graph.nodes(data=True)],
        "edges": [
            (node_map[source], node_map[target], dict(data))
            for source, target, data in graph.edges(data=True)
        ],
    }


def assert_same_labeled_graph(name: str, actual: nx.DiGraph, expected_data: dict[str, list[tuple]]) -> None:
    expected = nx.DiGraph()
    expected.add_nodes_from(
        (node, {key: value for key, value in data.items() if key != "pos"})
        for node, data in expected_data["nodes"]
    )
    expected.add_edges_from(expected_data["edges"])
    if not nx.is_isomorphic(
        actual,
        expected,
        node_match=lambda left, right: {
            key: value for key, value in left.items() if key != "pos"
        } == {
            key: value for key, value in right.items() if key != "pos"
        },
        edge_match=lambda left, right: left == right,
    ):
        raise AssertionError(
            f"{name} mismatch\nactual={graph_data(actual)}\nexpected={graph_data(expected)}"
        )
    print(f"{name}: ok")


EXPECTED_C_TRANSFORM_APPLY_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node"}),
        (1, {"label": "b", "type": "node"}),
        (2, {"label": "a", "type": "$X"}),
        (3, {"label": "$Ep", "type": "$Ep"}),
        (4, {"label": "$Ea", "type": "$Ea"}),
        (5, {"label": "c", "type": "node"}),
        (6, {"label": "$Etr", "type": "$Etr"}),
        (7, {"label": "c", "type": "node"}),
        (8, {"label": "$Ea", "type": "$Ea"}),
    ],
    "edges": [
        (0, 1, {"type": "N"}),
        (0, 4, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (3, 2, {"type": "T"}),
        (3, 6, {"type": "Tr"}),
        (2, 5, {"type": "Tr"}),
        (4, 3, {"type": "T"}),
        (4, 8, {"type": "Tr"}),
        (5, 6, {"type": "T"}),
        (5, 7, {"type": "M"}),
        (6, 8, {"type": "O"}),
        (7, 8, {"type": "T"}),
        (7, 1, {"type": "N"}),
    ],
}


EXPECTED_X_TRANSFORM_APPLY_GRAPH = {
    "nodes": [
        (0, {"label": "a", "type": "node", "pos": (0.0, 5.0)}),
        (1, {"label": "b", "type": "node", "pos": (1.0, 5.0)}),

        (2, {"label": "$X1", "type": "$X", "pos": (3.6, 5.0)}),
        (3, {"label": "$X2", "type": "$X", "pos": (4.8, 5.0)}),

        (4, {"label": "$Ep", "type": "$Ep", "pos": (3.0, 4.4)}),
        (5, {"label": "$Ea", "type": "$Ea", "pos": (0.6, 4.25)}),

        (6, {"label": "$X1", "type": "$X", "pos": (4.2, 2.1)}),
        (7, {"label": "$X2", "type": "$X", "pos": (5.5, 2.1)}),
        (8, {"label": "$X2", "type": "$X", "pos": (6.7, 2.1)}),

        (9, {"label": "$Etr", "type": "$Etr", "pos": (3.2, 2.0)}),
        (10, {"label": "$Ea", "type": "$Ea", "pos": (0.65, 2.0)}),

        (11, {"label": "a", "type": "node", "pos": (-1.25, 0.75)}),
        (12, {"label": "b", "type": "node", "pos": (-0.25, 0.75)}),
        (13, {"label": "b", "type": "node", "pos": (0.75, 0.75)}),
    ],

    "edges": [
        # input graph, top-left
        (0, 1, {"type": "N"}),
        (0, 5, {"type": "T"}),
        (0, 2, {"type": "M"}),
        (1, 5, {"type": "T"}),
        (1, 3, {"type": "M"}),

        # connect input entity to pattern entity
        (5, 4, {"type": "T"}),

        # transformation pattern, top/right
        (2, 3, {"type": "N"}),
        (4, 2, {"type": "T"}),
        (4, 3, {"type": "T"}),

        # transformation outputs
        (4, 9, {"type": "Tr"}),
        (2, 6, {"type": "Tr"}),
        (3, 7, {"type": "Tr"}),
        (3, 8, {"type": "Tr"}),

        # lower transformed pattern
        (6, 7, {"type": "N"}),
        (7, 8, {"type": "N"}),
        (6, 9, {"type": "T"}),
        (6, 11, {"type": "M"}),
        (7, 9, {"type": "T"}),
        (7, 12, {"type": "M"}),
        (8, 9, {"type": "T"}),
        (8, 13, {"type": "M"}),

        # result entity
        (9, 10, {"type": "O"}),
        (5, 10, {"type": "Tr"}),

        # resulted graph, bottom-left
        (11, 12, {"type": "N"}),
        (12, 13, {"type": "N"}),
        (11, 10, {"type": "T"}),
        (12, 10, {"type": "T"}),
        (13, 10, {"type": "T"}),
    ],
}


def build_label_a_transform_graph(
    transform_graph: nx.DiGraph,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]] | None = None,
) -> nx.DiGraph:
    model = make_ab_model()
    pattern = node_pattern(label="a", type=WILDCARD)
    matches = find_pattern(model.G_base, pattern)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)

    transform_aggregation_id = add_transform(model, transform_graph, pattern_id, pattern_to_transform)
    apply_transformation(model, transform_aggregation_id, pattern_id)
    return model.G_base


def build_a_to_c_transform_graph() -> nx.DiGraph:
    return build_label_a_transform_graph(
        constant_c_transform_graph(),
        pattern_to_transform=[(0, "c")],
    )


def run_label_a_transform(
    transform_graph: nx.DiGraph,
    transform_name: str,
    pattern_to_transform: dict[Any, Any] | list[tuple[Any, Any]] | None = None,
) -> nx.DiGraph:
    graph = build_label_a_transform_graph(transform_graph, pattern_to_transform)
    output_path = Path(__file__).with_name("glued_graphs") / f"transformation_{transform_name}.png"
    visualize_glued_graph(graph, output_path, title=f"transformation {transform_name}")
    print(f"saved: {output_path}")
    return graph


def build_x1_x2_transform_apply_graph() -> nx.DiGraph:
    model = make_ab_model()
    pattern = x1_x2_pattern()
    matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)

    transform_aggregation_id = add_transform(
        model,
        x1_x2_transform_graph(),
        pattern_id,
        pattern_to_transform=[(0, "x1"), (1, "x2a"), (1, "x2b")],
    )
    apply_transformation(model, transform_aggregation_id, pattern_id)
    return model.G_base


def run_x1_x2_transform() -> nx.DiGraph:
    graph = build_x1_x2_transform_apply_graph()
    output_path = Path(__file__).with_name("glued_graphs") / "transformation_x1_x2.png"
    visualize_glued_graph(graph, output_path, title="transformation x1 x2")
    print(f"saved: {output_path}")
    return graph


if __name__ == "__main__":
    c_graph = run_label_a_transform(
        constant_c_transform_graph(),
        "a_to_c",
        pattern_to_transform=[(0, "c")],
    )
    assert_same_labeled_graph("a to c", c_graph, EXPECTED_C_TRANSFORM_APPLY_GRAPH)

    x_graph = run_x1_x2_transform()
    assert_same_labeled_graph("x to x", x_graph, EXPECTED_X_TRANSFORM_APPLY_GRAPH)
