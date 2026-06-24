from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from example_graphs import G_base, make_ab_model
from graph_transformation_library.helpers import check_example_module, iter_example_modules
from matcher import WILDCARD, multi_wildcard_matcher
from model import Model
from searcher import find_loop_paths, find_path_family, find_pattern
from aggregation import glue_patterns
from function_node import apply_function
from vis import _transformation_neighborhood_pos


COUNT_NODES_FUNCTION_TEXT = """
def count_nodes(input_subgraph):
    output = nx.DiGraph()
    output.add_node("count", label=str(input_subgraph.number_of_nodes()), type="node")
    return output
"""


def node_pattern(*, label: str = WILDCARD, type: str = WILDCARD) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("n", label=label, type=type)
    return pattern


def ab_pattern() -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("a", label="a", type="node")
    pattern.add_node("b", label="b", type="node")
    pattern.add_edge("a", "b", type="N")
    return pattern


def loop_pattern(label: str, type: str = "node") -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("x", label=label, type=type)
    pattern.add_edge("x", "x", type="N")
    return pattern


def path_family_pattern(start_label: str, end_label: str) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("act1", label=start_label, type="act")
    pattern.add_node("x", label=WILDCARD, type=WILDCARD)
    pattern.add_node("act2", label=end_label, type="act")
    pattern.add_edge("act1", "x", type="N")
    pattern.add_edge("x", "x", type="N")
    pattern.add_edge("x", "act2", type="N")
    return pattern


def three_node_label_pattern(left_label: str, edge_label: str, right_label: str) -> nx.DiGraph:
    pattern = nx.DiGraph()
    pattern.add_node("left", label=left_label, type="node")
    pattern.add_node("middle", label=edge_label, type="node")
    pattern.add_node("right", label=right_label, type="node")
    pattern.add_edge("left", "middle", type="N")
    pattern.add_edge("middle", "right", type="N")
    return pattern


def make_label_sequence_model(labels: list[str]) -> Model:
    model = Model()
    nodes = [model.add_node(label=label, type="node") for label in labels]
    model.G_base.add_edges_from(
        (source, target, {"type": "N"})
        for source, target in zip(nodes, nodes[1:])
    )
    model.G_current = model.G_base.copy()
    return model


def make_memory_model_from_last_run(limit: int = 100) -> Model:
    path = Path(__file__).resolve().parents[1] / "collorizing" / "last_run.json"
    memory_graph = json.loads(path.read_text())["memory_graph"]
    model = Model()
    node_map = {}
    for node in memory_graph["nodes"][:limit]:
        attrs = {key: value for key, value in node.items() if key not in {"id", "label", "type"}}
        node_map[node["id"]] = model.add_node(node["label"], node["type"], **attrs)
    for edge in memory_graph["edges"]:
        if edge["from"] in node_map and edge["to"] in node_map:
            attrs = {key: value for key, value in edge.items() if key not in {"from", "to", "type"}}
            model.add_edge(node_map[edge["from"]], node_map[edge["to"]], edge["type"], **attrs)
    return model


def labels_for_matches(graph: nx.DiGraph, matches: list) -> list[tuple[str, ...]]:
    rows = set()
    for match in matches:
        ordered_pattern_nodes = sorted(match.mapping)
        rows.add(tuple(graph.nodes[match.mapping[node]]["label"] for node in ordered_pattern_nodes))
    return sorted(rows)


def graph_data(graph: nx.DiGraph) -> dict[str, list[tuple]]:
    node_map = {node: index for index, node in enumerate(graph.nodes)}
    return {
        "nodes": [(node_map[node], dict(data)) for node, data in graph.nodes(data=True)],
        "edges": [
            (node_map[source], node_map[target], dict(data))
            for source, target, data in graph.edges(data=True)
        ],
    }


def assert_same_labeled_graph(test_case: unittest.TestCase, actual: nx.DiGraph, expected: nx.DiGraph) -> None:
    test_case.assertTrue(
        nx.is_isomorphic(
            actual,
            expected,
            node_match=lambda left, right: {
                key: value for key, value in left.items() if key != "pos"
            } == {
                key: value for key, value in right.items() if key != "pos"
            },
            edge_match=lambda left, right: left == right,
        ),
        f"actual={graph_data(actual)}\nexpected={graph_data(expected)}",
    )


def glue_model(model: Model, pattern: nx.DiGraph) -> int:
    matches = find_pattern(model.G_base, pattern)
    pattern_id = model.add_pattern(pattern)
    glue_patterns(model, matches, pattern_id)
    return pattern_id


def apply_count_nodes(model: Model, pattern_id: int) -> list[nx.DiGraph]:
    model.add_function("count_nodes", COUNT_NODES_FUNCTION_TEXT, pattern_id)
    return apply_function(model, function_name="count_nodes")


def make_count_nodes_ground_truth_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(0, label="a", type="node")
    graph.add_node(1, label="b", type="node")
    graph.add_node(2, label="$Ea", type="$Ea")
    graph.add_node(3, label="$Ep", type="$Ep")
    graph.add_node(4, label="a", type="$X")
    graph.add_node(5, label="count_nodes", type="func")
    graph.add_node(6, label="1", type="node")
    graph.add_node(7, label="$Ea", type="$Ea")

    graph.add_edge(0, 1, type="N")
    graph.add_edge(0, 2, type="T")
    graph.add_edge(0, 4, type="M")
    graph.add_edge(2, 3, type="T")
    graph.add_edge(3, 4, type="T")
    graph.add_edge(3, 5, type="F")
    graph.add_edge(5, 7, type="O")
    graph.add_edge(2, 7, type="F")
    graph.add_edge(6, 7, type="T")
    return graph


EXPECTED_GLUE_GRAPHS = {
    "ab_glue_label_a": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "a", "type": "$X"}),
            (3, {"label": "$Ep", "type": "$Ep"}),
            (4, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 4, {"type": "T"}),
            (0, 2, {"type": "M"}),
            (3, 2, {"type": "T"}),
            (4, 3, {"type": "T"}),
        ],
    },
    "ab_glue_ab": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "a", "type": "node"}),
            (3, {"label": "b", "type": "node"}),
            (4, {"label": "$Ep", "type": "$Ep"}),
            (5, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 5, {"type": "T"}),
            (0, 2, {"type": "M"}),
            (1, 5, {"type": "T"}),
            (1, 3, {"type": "M"}),
            (2, 3, {"type": "N"}),
            (4, 2, {"type": "T"}),
            (4, 3, {"type": "T"}),
            (5, 4, {"type": "T"}),
        ],
    },
    "ab_glue_wildcard_label_type": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "$X", "type": "$X"}),
            (3, {"label": "$Ep", "type": "$Ep"}),
            (4, {"label": "$Ea", "type": "$Ea"}),
            (5, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 4, {"type": "T"}),
            (0, 2, {"type": "M"}),
            (1, 5, {"type": "T"}),
            (1, 2, {"type": "M"}),
            (3, 2, {"type": "T"}),
            (4, 3, {"type": "T"}),
            (5, 3, {"type": "T"}),
        ],
    },
    "abcab_glue_label_a": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "c", "type": "node"}),
            (3, {"label": "a", "type": "node"}),
            (4, {"label": "b", "type": "node"}),
            (5, {"label": "a", "type": "$X"}),
            (6, {"label": "$Ep", "type": "$Ep"}),
            (7, {"label": "$Ea", "type": "$Ea"}),
            (8, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 7, {"type": "T"}),
            (0, 5, {"type": "M"}),
            (1, 2, {"type": "N"}),
            (2, 3, {"type": "N"}),
            (3, 4, {"type": "N"}),
            (3, 8, {"type": "T"}),
            (3, 5, {"type": "M"}),
            (6, 5, {"type": "T"}),
            (7, 6, {"type": "T"}),
            (8, 6, {"type": "T"}),
        ],
    },
    "abcab_glue_ab": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "c", "type": "node"}),
            (3, {"label": "a", "type": "node"}),
            (4, {"label": "b", "type": "node"}),
            (5, {"label": "a", "type": "node"}),
            (6, {"label": "b", "type": "node"}),
            (7, {"label": "$Ep", "type": "$Ep"}),
            (8, {"label": "$Ea", "type": "$Ea"}),
            (9, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 8, {"type": "T"}),
            (0, 5, {"type": "M"}),
            (1, 2, {"type": "N"}),
            (1, 8, {"type": "T"}),
            (1, 6, {"type": "M"}),
            (2, 3, {"type": "N"}),
            (3, 4, {"type": "N"}),
            (3, 9, {"type": "T"}),
            (3, 5, {"type": "M"}),
            (4, 9, {"type": "T"}),
            (4, 6, {"type": "M"}),
            (5, 6, {"type": "N"}),
            (7, 5, {"type": "T"}),
            (7, 6, {"type": "T"}),
            (8, 7, {"type": "T"}),
            (9, 7, {"type": "T"}),
        ],
    },
    "abcab_glue_wildcard_label_type": {
        "nodes": [
            (0, {"label": "a", "type": "node"}),
            (1, {"label": "b", "type": "node"}),
            (2, {"label": "c", "type": "node"}),
            (3, {"label": "a", "type": "node"}),
            (4, {"label": "b", "type": "node"}),
            (5, {"label": "$X", "type": "$X"}),
            (6, {"label": "$Ep", "type": "$Ep"}),
            (7, {"label": "$Ea", "type": "$Ea"}),
            (8, {"label": "$Ea", "type": "$Ea"}),
            (9, {"label": "$Ea", "type": "$Ea"}),
            (10, {"label": "$Ea", "type": "$Ea"}),
            (11, {"label": "$Ea", "type": "$Ea"}),
        ],
        "edges": [
            (0, 1, {"type": "N"}),
            (0, 7, {"type": "T"}),
            (0, 5, {"type": "M"}),
            (1, 2, {"type": "N"}),
            (1, 8, {"type": "T"}),
            (1, 5, {"type": "M"}),
            (2, 3, {"type": "N"}),
            (2, 9, {"type": "T"}),
            (2, 5, {"type": "M"}),
            (3, 4, {"type": "N"}),
            (3, 10, {"type": "T"}),
            (3, 5, {"type": "M"}),
            (4, 11, {"type": "T"}),
            (4, 5, {"type": "M"}),
            (6, 5, {"type": "T"}),
            (7, 6, {"type": "T"}),
            (8, 6, {"type": "T"}),
            (9, 6, {"type": "T"}),
            (10, 6, {"type": "T"}),
            (11, 6, {"type": "T"}),
        ],
    },
}


class ABGraphTest(unittest.TestCase):
    def test_searcher_on_ab(self) -> None:
        matches = find_pattern(G_base, node_pattern(label="a", type="node"))
        self.assertEqual(len(matches), 1)
        self.assertEqual(G_base.nodes[matches[0].mapping["n"]]["label"], "a")

        matches = find_pattern(G_base, node_pattern(label="b", type="node"))
        self.assertEqual(len(matches), 1)
        self.assertEqual(G_base.nodes[matches[0].mapping["n"]]["label"], "b")

        matches = find_pattern(G_base, ab_pattern())
        self.assertEqual(len(matches), 1)

        matches = find_pattern(G_base, node_pattern(label=WILDCARD, type="node"))
        labels = sorted(G_base.nodes[match.mapping["n"]]["label"] for match in matches)
        self.assertEqual(labels, ["a", "b"])

    def test_named_wildcards_with_different_names_require_different_labels(self) -> None:
        graph = make_label_sequence_model(["a", "a", "a", "b"]).G_base
        pattern = nx.DiGraph()
        pattern.add_node("left", label="$X1", type="node")
        pattern.add_node("right", label="$X2", type="node")
        pattern.add_edge("left", "right", type="N")

        matches = find_pattern(graph, pattern, matcher=multi_wildcard_matcher)

        self.assertEqual(labels_for_matches(graph, matches), [("a", "b")])

    def test_repeated_named_wildcard_requires_same_label(self) -> None:
        graph = make_label_sequence_model(["b", "a", "b", "a", "a", "a", "a", "a", "b"]).G_base
        pattern = three_node_label_pattern("$X1", "a", "$X1")

        matches = find_pattern(graph, pattern, matcher=multi_wildcard_matcher)

        self.assertEqual(labels_for_matches(graph, matches), [("a", "a", "a"), ("b", "a", "b")])

    def test_anonymous_wildcard_does_not_bind_across_uses(self) -> None:
        graph = make_label_sequence_model(["a", "a", "b", "a", "a", "a", "b", "a", "a"]).G_base
        pattern = three_node_label_pattern(WILDCARD, "a", WILDCARD)

        matches = find_pattern(graph, pattern, matcher=multi_wildcard_matcher)

        self.assertEqual(
            labels_for_matches(graph, matches),
            [("a", "a", "a"), ("a", "a", "b"), ("b", "a", "a")],
        )

    def test_loop_pattern_expands_repeated_paths(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("a1", label="a1", type="node")
        graph.add_node("a2", label="a2", type="node")
        graph.add_edge("a1", "a1", type="N")
        graph.add_edge("a2", "a2", type="Other")

        matches = find_loop_paths(graph, loop_pattern("a1"), max_repetitions=2)

        self.assertEqual([match.path for match in matches], [("a1", "a1"), ("a1", "a1", "a1")])
        self.assertEqual([match.repetitions for match in matches], [1, 2])

    def test_path_family_matches_memory_until_first_end_action_and_glues(self) -> None:
        model = make_memory_model_from_last_run(limit=100)
        pattern = path_family_pattern("1", "2")

        matches = find_path_family(model.G_base, pattern, max_length=20)

        self.assertEqual(len(matches), 4)
        for match in matches:
            labels = [model.G_base.nodes[node]["label"] for node in match.path]
            types = [model.G_base.nodes[node]["type"] for node in match.path]
            self.assertEqual((labels[0], types[0]), ("1", "act"))
            self.assertEqual((labels[-1], types[-1]), ("2", "act"))
            self.assertNotIn(("2", "act"), list(zip(labels, types))[1:-1])

        pattern_id = model.add_pattern(pattern)
        glue_patterns(model, matches, pattern_id)
        input_eas = [
            source
            for source, _, data in model.G_base.in_edges(pattern_id, data=True)
            if data.get("type") == "T"
        ]
        self.assertEqual(len(input_eas), 4)

    def test_glued_graphs_match_expected_dicts(self) -> None:
        graph_runs = {
            "ab": make_ab_model,
            "abcab": lambda: make_label_sequence_model(["a", "b", "c", "a", "b"]),
        }
        pattern_runs = {
            "glue_label_a": node_pattern(label="a", type=WILDCARD),
            "glue_ab": ab_pattern(),
            "glue_wildcard_label_type": node_pattern(label=WILDCARD, type=WILDCARD),
        }

        for graph_name, model_factory in graph_runs.items():
            for pattern_name, pattern in pattern_runs.items():
                with self.subTest(graph=graph_name, pattern=pattern_name):
                    model = model_factory()
                    glue_model(model, pattern)
                    self.assertEqual(
                        graph_data(model.G_base),
                        EXPECTED_GLUE_GRAPHS[f"{graph_name}_{pattern_name}"],
                    )

    def test_apply_function_builds_single_ground_truth_graph(self) -> None:
        model = make_ab_model()
        pattern_id = glue_model(model, node_pattern(label="a", type=WILDCARD))
        apply_count_nodes(model, pattern_id)

        assert_same_labeled_graph(self, model.G_base, make_count_nodes_ground_truth_graph())

    def test_apply_function_on_all_ab_and_abcab_patterns(self) -> None:
        graph_runs = {
            "ab": (make_ab_model, {
                "glue_label_a": ["1"],
                "glue_ab": ["2"],
                "glue_wildcard_label_type": ["1", "1"],
            }),
            "abcab": (
                lambda: make_label_sequence_model(["a", "b", "c", "a", "b"]),
                {
                    "glue_label_a": ["1", "1"],
                    "glue_ab": ["2", "2"],
                    "glue_wildcard_label_type": ["1", "1", "1", "1", "1"],
                },
            ),
        }
        pattern_runs = {
            "glue_label_a": node_pattern(label="a", type=WILDCARD),
            "glue_ab": ab_pattern(),
            "glue_wildcard_label_type": node_pattern(label=WILDCARD, type=WILDCARD),
        }

        for graph_name, (model_factory, expected_counts) in graph_runs.items():
            for pattern_name, pattern in pattern_runs.items():
                with self.subTest(graph=graph_name, pattern=pattern_name):
                    model = model_factory()
                    pattern_id = glue_model(model, pattern)
                    outputs = apply_count_nodes(model, pattern_id)
                    count_labels = [
                        data["label"]
                        for output in outputs
                        for _, data in output.nodes(data=True)
                    ]
                    self.assertEqual(count_labels, expected_counts[pattern_name])

    def test_graph_transformation_library_examples(self) -> None:
        modules = iter_example_modules()
        self.assertGreater(len(modules), 0)
        for module in modules:
            with self.subTest(example=module.NAME):
                check_example_module(module)

    def test_transformation_neighborhood_layout_quadrants(self) -> None:
        graph = nx.DiGraph()
        graph.add_node(0, label="a", type="node")
        graph.add_node(1, label="b", type="node")
        graph.add_node(2, label="$Ea", type="$Ea")
        graph.add_node(3, label="$Ea", type="$Ea")
        graph.add_node(4, label="$Ep", type="$Ep")
        graph.add_node(5, label="p1", type="node")
        graph.add_node(6, label="p2", type="node")
        graph.add_node(7, label="$Etr", type="$Etr")
        graph.add_node(8, label="t1", type="node")
        graph.add_node(9, label="t2", type="node")
        graph.add_node(10, label="$Ea", type="$Ea")
        graph.add_node(11, label="$Ea", type="$Ea")
        graph.add_node(12, label="o1", type="node")
        graph.add_node(13, label="o2", type="node")

        graph.add_edge(0, 2, type="T")
        graph.add_edge(1, 3, type="T")
        graph.add_edge(2, 4, type="T")
        graph.add_edge(3, 4, type="T")
        graph.add_edge(4, 5, type="T")
        graph.add_edge(4, 6, type="T")
        graph.add_edge(4, 7, type="Tr")
        graph.add_edge(8, 7, type="T")
        graph.add_edge(9, 7, type="T")
        graph.add_edge(7, 10, type="O")
        graph.add_edge(7, 11, type="O")
        graph.add_edge(12, 10, type="T")
        graph.add_edge(13, 11, type="T")

        pos = _transformation_neighborhood_pos(graph, 7)

        self.assertEqual(pos[2], (0.0, 1.0))
        self.assertEqual(pos[3], (-1.0, 1.0))
        self.assertEqual(pos[4], (1.0, 1.0))
        self.assertEqual(pos[7], (1.0, 0.0))
        self.assertEqual(pos[10], (0.0, 0.0))
        self.assertEqual(pos[11], (-1.0, 0.0))

        for node in [0, 1]:
            self.assertLess(pos[node][0], 0)
            self.assertGreater(pos[node][1], 1)
        for node in [5, 6]:
            self.assertGreater(pos[node][0], 1)
            self.assertGreater(pos[node][1], 1)
        for node in [8, 9]:
            self.assertGreater(pos[node][0], 0)
            self.assertLess(pos[node][1], 0)
        for node in [12, 13]:
            self.assertLess(pos[node][0], 0)
            self.assertLess(pos[node][1], 0)


if __name__ == "__main__":
    unittest.main()
