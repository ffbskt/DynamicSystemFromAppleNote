from __future__ import annotations

import unittest
from typing import Any

import networkx as nx

from project_ds import (
    Model,
    add_transform,
    apply_transformation,
    find_pattern,
    glue_patterns,
    multi_wildcard_matcher,
)


def make_label_sequence_model(labels: list[str]) -> Model:
    model = Model()
    nodes = [model.add_node(label=label, type="node") for label in labels]
    for source, target in zip(nodes, nodes[1:]):
        model.add_edge(source, target, type="N")
    return model


def pattern_a() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", label="a", type="$X")
    return graph


def transform_c() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("c", label="c", type="node")
    return graph


def pattern_x1_x2() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("x1", label="$X1", type="$X")
    graph.add_node("x2", label="$X2", type="$X")
    graph.add_edge("x1", "x2", type="N")
    return graph


def transform_x1_x2_x2() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("x1", label="$X1", type="$X")
    graph.add_node("x2a", label="$X2", type="$X")
    graph.add_node("x2b", label="$X2", type="$X")
    graph.add_edge("x1", "x2a", type="N")
    graph.add_edge("x2a", "x2b", type="N")
    return graph


def pattern_ab() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", label="a", type="node")
    graph.add_node("b", label="b", type="node")
    graph.add_edge("a", "b", type="N")
    return graph


def transform_cc() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("c1", label="c", type="node")
    graph.add_node("c2", label="c", type="node")
    graph.add_edge("c1", "c2", type="N")
    return graph


def graph_nodes_by_label(graph: nx.DiGraph, label: str) -> list[Any]:
    return [node for node, data in graph.nodes(data=True) if data.get("label") == label]


def edge_types(graph: nx.DiGraph) -> set[str]:
    return {data.get("type") for _, _, data in graph.edges(data=True)}


class GlueTransformationTest(unittest.TestCase):
    def test_glue_links_current_nodes_to_pattern_nodes(self) -> None:
        model = make_label_sequence_model(["a", "b"])
        pattern = pattern_a()
        matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
        pattern_id = model.add_pattern(pattern)

        glue_patterns(model, matches, pattern_id)

        ep_nodes = [node for node, data in model.G_base.nodes(data=True) if data.get("type") == "$Ep"]
        ea_nodes = [node for node, data in model.G_base.nodes(data=True) if data.get("type") == "$Ea"]
        pattern_nodes = model.NC.pattern2nodes[pattern_id]

        self.assertEqual(len(matches), 1)
        self.assertEqual(len(ep_nodes), 1)
        self.assertEqual(len(ea_nodes), 1)
        self.assertTrue(model.G_base.has_edge(matches[0].mapping["a"], pattern_nodes[0]))
        self.assertEqual(model.G_base.edges[matches[0].mapping["a"], pattern_nodes[0]]["type"], "M")
        self.assertTrue(model.G_base.has_edge(matches[0].mapping["a"], ea_nodes[0]))
        self.assertTrue(model.G_base.has_edge(ea_nodes[0], pattern_id))

    def test_a_to_c_materializes_current_pattern_transform_output_chain(self) -> None:
        model = make_label_sequence_model(["a", "b"])
        pattern = pattern_a()
        matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
        pattern_id = model.add_pattern(pattern)
        glue_patterns(model, matches, pattern_id)
        etr_id = add_transform(model, transform_c(), pattern_id, pattern_to_transform=[(0, "c")])

        apply_transformation(model, etr_id, pattern_id)

        current_a = graph_nodes_by_label(model.G_base, "a")[0]
        pattern_a_node = model.NC.pattern2nodes[pattern_id][0]
        transform_c_node = [
            node
            for node in model.G_base.predecessors(etr_id)
            if model.G_base.nodes[node].get("label") == "c"
        ][0]
        output_c_node = [
            target
            for _, target, data in model.G_base.out_edges(transform_c_node, data=True)
            if data.get("type") == "M"
        ][0]

        self.assertEqual(model.G_base.edges[current_a, pattern_a_node]["type"], "M")
        self.assertEqual(model.G_base.edges[pattern_a_node, transform_c_node]["type"], "Tr")
        self.assertEqual(model.G_base.edges[transform_c_node, output_c_node]["type"], "M")
        self.assertEqual(model.G_base.nodes[output_c_node], {"label": "c", "type": "node"})
        self.assertIn("O", edge_types(model.G_base))

    def test_named_wildcards_copy_values_and_duplicate_x2(self) -> None:
        model = make_label_sequence_model(["a", "b"])
        pattern = pattern_x1_x2()
        matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
        pattern_id = model.add_pattern(pattern)
        glue_patterns(model, matches, pattern_id)
        etr_id = add_transform(
            model,
            transform_x1_x2_x2(),
            pattern_id,
            pattern_to_transform=[(0, "x1"), (1, "x2a"), (1, "x2b")],
        )

        apply_transformation(model, etr_id, pattern_id)

        output_ea = [
            target
            for _, target, data in model.G_base.out_edges(etr_id, data=True)
            if data.get("type") == "O"
        ][0]
        output_nodes = [
            source
            for source, _, data in model.G_base.in_edges(output_ea, data=True)
            if data.get("type") == "T"
        ]
        output_labels = sorted(model.G_base.nodes[node]["label"] for node in output_nodes)
        output_edges = [
            (model.G_base.nodes[source]["label"], model.G_base.nodes[target]["label"])
            for source, target, data in model.G_base.subgraph(output_nodes).edges(data=True)
            if data.get("type") == "N"
        ]

        self.assertEqual(output_labels, ["a", "b", "b"])
        self.assertEqual(output_edges, [("a", "b"), ("b", "b")])

    def test_boundary_edges_are_preserved_for_replacement(self) -> None:
        model = make_label_sequence_model(["h", "a", "m", "a", "b", "m"])
        pattern = pattern_ab()
        matches = find_pattern(model.G_base, pattern, matcher=multi_wildcard_matcher)
        pattern_id = model.add_pattern(pattern)
        glue_patterns(model, matches, pattern_id)
        etr_id = add_transform(model, transform_cc(), pattern_id, pattern_to_transform=[(0, "c1"), (1, "c2")])

        apply_transformation(model, etr_id, pattern_id)

        output_ea = [
            target
            for _, target, data in model.G_base.out_edges(etr_id, data=True)
            if data.get("type") == "O"
        ][0]
        output_nodes = [
            source
            for source, _, data in model.G_base.in_edges(output_ea, data=True)
            if data.get("type") == "T"
        ]
        c_outputs = [node for node in output_nodes if model.G_base.nodes[node]["label"] == "c"]
        self.assertEqual(len(c_outputs), 2)
        self.assertTrue(any(model.G_base.nodes[source]["label"] == "m" for source, target in model.G_base.in_edges(c_outputs[0])))
        self.assertTrue(any(model.G_base.nodes[target]["label"] == "m" for source, target in model.G_base.out_edges(c_outputs[1])))


if __name__ == "__main__":
    unittest.main()
