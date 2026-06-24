from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import unittest

import networkx as nx
from networkx.readwrite import json_graph


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.transformation import (
    count_second_level_aggregation_nodes,
    del_subg,
    find_pattern,
    g2eng,
    get_f_output,
    glue_patterns,
    lift_type_and_label_with_patterns,
    WILDCARD,
    wildcard_matcher,
)
from model import Model
from utils import load_graph, load_json


FIXTURE_G_SPACE = Path(__file__).resolve().parent / "g_space"
FIXTURE_GLUED_GRAPH = Path(__file__).resolve().parent / "glued_graph.json"


def load_fixture_graph():
    return load_graph(FIXTURE_G_SPACE)


def legacy_g2eng(graph):
    transformed = graph.copy()
    index = 0
    for source, target, data in list(graph.edges(data=True)):
        transformed.remove_edge(source, target)
        while f"EN:{index}" in transformed:
            index += 1
        en_node = f"EN:{index}"
        index += 1
        transformed.add_node(en_node, type="EN", label="EN")
        transformed.add_edge(source, en_node, **dict(data))
        transformed.add_edge(en_node, target, **dict(data))
    return transformed


def old_lift_property_sets(graph):
    model = Model()
    model.load_graph(graph)
    lifted = model.lift_type_and_label_to_property_nodes(update_current=False)

    type_labels = {
        str(data.get("label"))
        for _, data in lifted.nodes(data=True)
        if data.get("type") == "type"
    }
    label_labels = {
        str(data.get("label"))
        for _, data in lifted.nodes(data=True)
        if data.get("type") == "label"
    }
    type_label_pairs = set()
    for source, target, data in lifted.edges(data=True):
        if data.get("type") != "T" or data.get("role") != "type-label":
            continue
        source_data = lifted.nodes[source]
        target_data = lifted.nodes[target]
        type_label_pairs.add((str(source_data.get("label")), str(target_data.get("label"))))
    return type_labels, label_labels, type_label_pairs


def aggregation_labels(graph, aggregation_type):
    return {
        str(data.get("label"))
        for _, data in graph.nodes(data=True)
        if data.get("type") == aggregation_type
    }


def graph_signature(graph):
    node_sig = {
        str(node): tuple(sorted((str(key), str(value)) for key, value in data.items()))
        for node, data in graph.nodes(data=True)
    }
    edge_sig = {
        (
            str(source),
            str(target),
            tuple(sorted((str(key), str(value)) for key, value in data.items())),
        )
        for source, target, data in graph.edges(data=True)
    }
    return node_sig, edge_sig


def glued_graph_signature(graph):
    node_by_id = {
        node: tuple(sorted(
            (str(key), str(value))
            for key, value in data.items()
            if key not in {"source_nodes", "signature"}
        ))
        for node, data in graph.nodes(data=True)
    }
    nodes = sorted(node_by_id.values())
    edges = sorted(
        (
            node_by_id[source],
            node_by_id[target],
            tuple(sorted(
                (str(key), str(dict(value) if hasattr(value, "items") else value))
                for key, value in data.items()
            )),
        )
        for source, target, data in graph.edges(data=True)
    )
    return nodes, edges


def node_signature(data):
    return tuple(sorted((str(key), str(value)) for key, value in data.items()))


def signature_key(graph, match):
    graph_node = next(iter(match.graph_nodes))
    return repr(node_signature(graph.nodes[graph_node]))


def aggregation_for_original_node(graph, original_node, aggregation_prefix):
    for e_node in graph.successors(original_node):
        e_data = graph.nodes[e_node]
        if e_data.get("type") != "E":
            continue
        for aggregation_node in graph.successors(e_node):
            agg_data = graph.nodes[aggregation_node]
            if agg_data.get("type") == "AggregationNode" and str(aggregation_node).startswith(aggregation_prefix):
                return aggregation_node
    raise AssertionError(f"No aggregation node found for {original_node}")


def quotient_from_glue_abstraction(source_graph, abstraction_graph, aggregation_prefix):
    quotient = nx.DiGraph()
    original_to_aggregation = {
        node: aggregation_for_original_node(abstraction_graph, node, aggregation_prefix)
        for node in source_graph.nodes
    }

    for original_node, aggregation_node in original_to_aggregation.items():
        if aggregation_node not in quotient:
            original_data = dict(source_graph.nodes[original_node])
            quotient.add_node(
                aggregation_node,
                **original_data,
                count=0,
                source_nodes=[],
                signature=node_signature(original_data),
            )
        quotient.nodes[aggregation_node]["count"] += 1
        quotient.nodes[aggregation_node]["source_nodes"].append(original_node)

    for source, target, data in source_graph.edges(data=True):
        new_source = original_to_aggregation[source]
        new_target = original_to_aggregation[target]
        edge_type = str(data.get("type", "<missing>"))
        edge_role = str(data.get("role", "<missing>"))
        if not quotient.has_edge(new_source, new_target):
            quotient.add_edge(
                new_source,
                new_target,
                weight=0,
                type_counts=Counter(),
                role_counts=Counter(),
            )
        quotient.edges[new_source, new_target]["weight"] += 1
        quotient.edges[new_source, new_target]["type_counts"][edge_type] += 1
        quotient.edges[new_source, new_target]["role_counts"][edge_role] += 1
    return quotient


class TransformationTests(unittest.TestCase):
    def test_single_wildcard_node_pattern_matches_all_nodes(self):
        graph = load_fixture_graph()
        pattern = nx.DiGraph()
        pattern.add_node("node", type=WILDCARD, label=WILDCARD)
        pattern_list = find_pattern(graph, pattern, wildcard_matcher)

        self.assertEqual(len(pattern_list), graph.number_of_nodes())
        self.assertEqual(
            set().union(*(match.graph_nodes for match in pattern_list)),
            set(graph.nodes),
        )

    def test_single_wildcard_glues_all_nodes_to_one_second_level_node(self):
        graph = load_fixture_graph()
        pattern = nx.DiGraph()
        pattern.add_node("node", type=WILDCARD, label=WILDCARD)
        pattern_list = find_pattern(graph, pattern, wildcard_matcher)
        transformed = glue_patterns(graph, pattern_list)

        matched_nodes = set().union(*(match.graph_nodes for match in pattern_list))
        e_nodes = [
            node for node, data in transformed.nodes(data=True)
            if data.get("type") == "E"
        ]
        aggregation_nodes = [
            node for node, data in transformed.nodes(data=True)
            if data.get("type") == "AggregationNode"
        ]
        second_level_nodes = count_second_level_aggregation_nodes(transformed, matched_nodes)
        new_t_edges = [
            (source, target)
            for source, target, data in transformed.edges(data=True)
            if data.get("type") == "T"
        ]

        self.assertEqual(len(pattern_list), graph.number_of_nodes())
        self.assertEqual(len(matched_nodes), graph.number_of_nodes())
        self.assertEqual(len(e_nodes), graph.number_of_nodes())
        self.assertEqual(len(aggregation_nodes), 1)
        self.assertEqual(len(second_level_nodes), 1)
        self.assertEqual(len(new_t_edges), graph.number_of_nodes() * 2)
        self.assertEqual(
            transformed.number_of_nodes(),
            graph.number_of_nodes() + graph.number_of_nodes() + 1,
        )
        self.assertEqual(
            transformed.number_of_edges(),
            graph.number_of_edges() + graph.number_of_nodes() * 2,
        )

    def test_type_and_label_aggregations_match_old_lift(self):
        graph = load_fixture_graph()
        old_types, old_labels, old_pairs = old_lift_property_sets(graph)

        pattern = nx.DiGraph()
        pattern.add_node("node", type=WILDCARD, label=WILDCARD)
        pattern_list = find_pattern(graph, pattern, wildcard_matcher)
        lifted = lift_type_and_label_with_patterns(graph)

        new_types = aggregation_labels(lifted, "type")
        new_labels = aggregation_labels(lifted, "label")
        new_pairs = {
            (str(lifted.nodes[source].get("label")), str(lifted.nodes[target].get("label")))
            for source, target, data in lifted.edges(data=True)
            if data.get("type") == "T"
            and lifted.nodes[source].get("type") == "type"
            and lifted.nodes[target].get("type") == "label"
        }

        self.assertEqual(new_types, old_types)
        self.assertEqual(new_labels, old_labels)
        self.assertEqual(new_pairs, old_pairs)

    def test_del_subg_removes_single_node_pattern_and_reconnects_cross_product(self):
        graph = nx.DiGraph()
        graph.add_node("A", type="node", label="A")
        graph.add_node("X", type="node", label="X")
        graph.add_node("B", type="remove", label="B")
        graph.add_node("C", type="node", label="C")
        graph.add_node("E", type="node", label="E")
        graph.add_edges_from([
            ("A", "B"),
            ("X", "B"),
            ("B", "C"),
            ("B", "E"),
        ])

        pattern = nx.DiGraph()
        pattern.add_node("b", type="remove", label="B")
        pattern_list = find_pattern(graph, pattern, wildcard_matcher)
        reduced = del_subg(graph, pattern_list)

        self.assertNotIn("B", reduced.nodes)
        self.assertEqual(
            set(reduced.edges),
            {("A", "C"), ("A", "E"), ("X", "C"), ("X", "E")},
        )

    def test_del_subg_removes_internal_subgraph_pattern_and_reconnects_boundary(self):
        graph = nx.DiGraph()
        for node in ["A", "X", "F", "V", "C", "E"]:
            graph.add_node(node, type="node", label=node)
        graph.nodes["F"]["type"] = "f"
        graph.nodes["V"]["type"] = "v"
        graph.add_edges_from([
            ("A", "F"),
            ("X", "F"),
            ("F", "V"),
            ("V", "C"),
            ("V", "E"),
        ])

        pattern = nx.DiGraph()
        pattern.add_node("f", type="f", label="F")
        pattern.add_node("v", type="v", label="V")
        pattern.add_edge("f", "v")
        pattern_list = find_pattern(graph, pattern, wildcard_matcher)
        reduced = del_subg(graph, pattern_list)

        self.assertNotIn("F", reduced.nodes)
        self.assertNotIn("V", reduced.nodes)
        self.assertEqual(
            set(reduced.edges),
            {("A", "C"), ("A", "E"), ("X", "C"), ("X", "E")},
        )

    def test_g2eng_grows_graph_and_view_exposes_transformed_output_layer(self):
        graph = load_fixture_graph()
        old_en_graph = legacy_g2eng(graph)
        en_graph = g2eng(graph)
        output = get_f_output(en_graph, "func:g2eng")
        edge_count = graph.number_of_edges()

        new_nodes = set(en_graph.nodes) - set(graph.nodes)
        new_node_type_counts = Counter(
            en_graph.nodes[node].get("type")
            for node in new_nodes
        )
        edge_type_counts = Counter(
            data.get("type")
            for _, _, data in en_graph.edges(data=True)
        )
        output_edge_type_counts = Counter(
            data.get("type")
            for _, _, data in output.edges(data=True)
        )

        self.assertIn("func:g2eng", en_graph)
        self.assertEqual(new_node_type_counts["func"], 1)
        self.assertEqual(new_node_type_counts["$T"], edge_count)
        self.assertEqual(new_node_type_counts["$E"], edge_count)
        self.assertEqual(new_node_type_counts["NE"], edge_count)
        self.assertEqual(len(new_nodes), edge_count * 5 + 1)
        self.assertEqual(edge_type_counts["Tr"], edge_count * 6)
        self.assertEqual(edge_type_counts["T"], edge_count * 2)
        self.assertEqual(edge_type_counts["F"], graph.number_of_edges() + old_en_graph.number_of_edges())
        self.assertEqual(output.number_of_edges(), old_en_graph.number_of_edges())
        self.assertEqual(output_edge_type_counts["F"], old_en_graph.number_of_edges())

    def test_transformation_pipeline_matches_old_agent_glued_graph_fixture(self):
        graph = load_fixture_graph()
        old_glued = json_graph.node_link_graph(load_json(FIXTURE_GLUED_GRAPH, None), edges="links")

        lifted = lift_type_and_label_with_patterns(graph)
        en_graph = legacy_g2eng(lifted)
        pattern = nx.DiGraph()
        pattern.add_node("node", type=WILDCARD, label=WILDCARD)
        pattern_list = find_pattern(en_graph, pattern, wildcard_matcher)
        abstraction_graph = en_graph
        for signature in sorted({signature_key(en_graph, match) for match in pattern_list}):
            signature_matches = [
                match for match in pattern_list
                if signature_key(en_graph, match) == signature
            ]
            abstraction_graph = glue_patterns(
                abstraction_graph,
                signature_matches,
                {"id": f"signature:{signature}", "type": "AggregationNode", "label": signature},
            )
        new_glued = quotient_from_glue_abstraction(
            en_graph,
            abstraction_graph,
            aggregation_prefix="signature:",
        )

        self.assertEqual(glued_graph_signature(new_glued), glued_graph_signature(old_glued))


if __name__ == "__main__":
    unittest.main()
