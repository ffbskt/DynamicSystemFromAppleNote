from __future__ import annotations

import random
from pathlib import Path
import unittest

import networkx as nx

from neighbour.generation import generate_sample_graph, graph_from_data, load_library
from neighbour.search import SearchConfig, beam_search, exact_search, exact_search_all, random_search


def cycle_pattern(labels: tuple[str, ...] = ("a", "b", "c")) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for index, label in enumerate(labels):
        graph.add_node(f"p{index}", label=label, type="pattern")
    for index in range(len(labels)):
        graph.add_edge(
            f"p{index}",
            f"p{(index + 1) % len(labels)}",
            type="N",
            weight=1.0,
        )
    return graph


def generated_pair(node_count: int = 12) -> tuple[nx.MultiDiGraph, nx.MultiDiGraph]:
    pattern = cycle_pattern()
    memory = generate_sample_graph(
        pattern,
        random.Random(1),
        min_nodes=node_count,
        max_nodes=node_count,
    )
    return pattern, memory


def relabel_one_node(pattern: nx.MultiDiGraph, seed: int = 4) -> nx.MultiDiGraph:
    mutated = pattern.copy()
    node = random.Random(seed).choice(list(mutated.nodes))
    mutated.nodes[node]["label"] = "z"
    return mutated


def reverse_one_edge(pattern: nx.MultiDiGraph, seed: int = 4) -> nx.MultiDiGraph:
    mutated = pattern.copy()
    source, target, key = random.Random(seed).choice(list(mutated.edges(keys=True)))
    attrs = dict(mutated.edges[source, target, key])
    mutated.remove_edge(source, target, key)
    mutated.add_edge(target, source, **attrs)
    return mutated


def wildcard_loop_pattern() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_node("x", label="$X", type="$X")
    graph.add_edge("x", "x", type="N")
    return graph


def label_path(labels: tuple[str, ...]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for index, label in enumerate(labels):
        graph.add_node(f"m{index}", label=label, type="memory")
        if index > 0:
            graph.add_edge(f"m{index - 1}", f"m{index}", type="N", weight=1.0)
    return graph


def graph_from_rows(rows: list[tuple[str, str, str]]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for node_id, label, node_type in rows:
        graph.add_node(node_id, label=label, type=node_type)
    for (source, _, _), (target, _, _) in zip(rows, rows[1:]):
        graph.add_edge(source, target, type="N")
    return graph


def path_pattern(start_label: str, end_label: str, *, start_type: str = "act", end_type: str = "act") -> nx.MultiDiGraph:
    pattern = nx.MultiDiGraph()
    pattern.add_node("start", label=start_label, type=start_type)
    pattern.add_node("x", label="$X", type="$X")
    pattern.add_node("end", label=end_label, type=end_type)
    pattern.add_edge("start", "x", type="N")
    pattern.add_edge("x", "x", type="N")
    pattern.add_edge("x", "end", type="N")
    return pattern


def direct_en_pattern(
    start_label: str,
    end_label: str,
    max_num: str = "all",
    connection_type: str | None = None,
) -> nx.MultiDiGraph:
    pattern = nx.MultiDiGraph()
    pattern.add_node("start", label=start_label, type="node")
    pattern.add_node("edge", label="En", type="En")
    pattern.add_node("end", label=end_label, type="node")
    pattern.add_node("max", label=max_num, type="max_num")
    pattern.add_edge("start", "edge", type="N")
    pattern.add_edge("edge", "end", type="N")
    pattern.add_edge("edge", "max", type="N")
    if connection_type is not None:
        pattern.add_node("direction", label=connection_type, type="connection_type")
        pattern.add_edge("edge", "direction", type="N")
    return pattern


class ExactSearchTest(unittest.TestCase):
    def test_exact_search_covers_generated_walk_until_first_error(self) -> None:
        pattern, memory = generated_pair()
        result = exact_search(pattern, memory, SearchConfig(max_steps=memory.number_of_nodes()))

        self.assertEqual(result.score, 1.0)
        self.assertEqual(len(result.memory_path), memory.number_of_nodes())
        self.assertEqual(result.errors, ())

    def test_exact_search_score_falls_after_label_mutation(self) -> None:
        pattern, memory = generated_pair()
        original = exact_search(pattern, memory, SearchConfig(max_steps=memory.number_of_nodes()))
        mutated = exact_search(relabel_one_node(pattern), memory, SearchConfig(max_steps=memory.number_of_nodes()))

        self.assertLess(mutated.score, original.score)
        self.assertLess(mutated.score, 1.0)
        self.assertLess(len(mutated.memory_path), memory.number_of_nodes())

    def test_exact_search_named_wildcards_require_different_labels(self) -> None:
        pattern = nx.MultiDiGraph()
        pattern.add_node("p0", label="$X1", type="memory")
        pattern.add_node("p1", label="$X2", type="memory")
        pattern.add_node("p2", label="$X3", type="memory")
        pattern.add_edge("p0", "p1", type="N", weight=1.0)
        pattern.add_edge("p1", "p2", type="N", weight=1.0)

        full = exact_search(pattern, label_path(("a", "b", "c")), SearchConfig(max_steps=3))
        repeated = exact_search(pattern, label_path(("a", "a", "b")), SearchConfig(max_steps=3))

        self.assertEqual(full.score, 1.0)
        self.assertLess(repeated.score, 1.0)

    def test_exact_search_repeated_named_wildcard_requires_same_label(self) -> None:
        pattern = nx.MultiDiGraph()
        pattern.add_node("p0", label="$X1", type="memory")
        pattern.add_node("p1", label="a", type="memory")
        pattern.add_node("p2", label="$X1", type="memory")
        pattern.add_edge("p0", "p1", type="N", weight=1.0)
        pattern.add_edge("p1", "p2", type="N", weight=1.0)

        full = exact_search(pattern, label_path(("b", "a", "b")), SearchConfig(max_steps=3))
        broken = exact_search(pattern, label_path(("b", "a", "c")), SearchConfig(max_steps=3))

        self.assertEqual(full.score, 1.0)
        self.assertLess(broken.score, 1.0)


class RandomSearchTest(unittest.TestCase):
    def test_random_search_uses_ten_attempts_on_generated_walk(self) -> None:
        pattern, memory = generated_pair()
        result = random_search(
            pattern,
            memory,
            SearchConfig(max_steps=memory.number_of_nodes(), random_attempts=10, seed=2),
        )

        self.assertEqual(result.score, 1.0)
        self.assertEqual(len(result.memory_path), memory.number_of_nodes())

    def test_random_search_score_falls_after_label_mutation(self) -> None:
        pattern, memory = generated_pair()
        config = SearchConfig(max_steps=memory.number_of_nodes(), random_attempts=10, seed=2)

        original = random_search(pattern, memory, config)
        mutated = random_search(relabel_one_node(pattern), memory, config)

        self.assertLess(mutated.score, original.score)
        self.assertLess(mutated.score, 1.0)
        self.assertGreater(len(mutated.errors), 0)


class BeamSearchTest(unittest.TestCase):
    def test_beam_search_covers_generated_walk(self) -> None:
        pattern, memory = generated_pair()
        result = beam_search(
            pattern,
            memory,
            SearchConfig(max_steps=memory.number_of_nodes(), beam_width=8),
        )

        self.assertEqual(result.score, 1.0)
        self.assertEqual(len(result.memory_path), memory.number_of_nodes())

    def test_beam_search_score_falls_after_edge_mutation(self) -> None:
        pattern, memory = generated_pair()
        config = SearchConfig(max_steps=memory.number_of_nodes(), beam_width=8)

        original = beam_search(pattern, memory, config)
        mutated = beam_search(reverse_one_edge(pattern), memory, config)

        self.assertLess(mutated.score, original.score)
        self.assertLess(mutated.score, 1.0)
        self.assertLess(len(mutated.memory_path), memory.number_of_nodes())


class EnSearchTest(unittest.TestCase):
    def test_direct_en_all_matches_all_child_targets(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a1", label="a1", type="node")
        for node in ["a2", "a2p", "a2pp"]:
            graph.add_node(node, label="a2", type="node")
            graph.add_edge("a1", node, type="N")

        matches = exact_search_all(direct_en_pattern("a1", "a2", "all"), graph, SearchConfig(max_steps=2))
        paths = sorted(result.memory_path for result in matches if len(result.memory_path) == 2)

        self.assertEqual(paths, [("a1", "a2"), ("a1", "a2p"), ("a1", "a2pp")])

    def test_direct_en_max_num_two_keeps_first_two_child_targets(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a1", label="a1", type="node")
        for node in ["a2", "a2p", "a2pp"]:
            graph.add_node(node, label="a2", type="node")
            graph.add_edge("a1", node, type="N")

        matches = exact_search_all(direct_en_pattern("a1", "a2", "2"), graph, SearchConfig(max_steps=2))
        paths = sorted(result.memory_path for result in matches if len(result.memory_path) == 2)

        self.assertEqual(paths, [("a1", "a2"), ("a1", "a2p")])

    def test_direct_en_max_num_zero_matches_no_child_targets(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a1", label="a1", type="node")
        graph.add_node("a2", label="a2", type="node")
        graph.add_edge("a1", "a2", type="N")

        matches = exact_search_all(direct_en_pattern("a1", "a2", "0"), graph, SearchConfig(max_steps=2))

        self.assertEqual([result for result in matches if len(result.memory_path) == 2], [])

    def test_direct_en_parent_connection_type_walks_to_parent(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a1", label="a1", type="node")
        graph.add_node("a2", label="a2", type="node")
        graph.add_edge("a1", "a2", type="N")

        matches = exact_search_all(
            direct_en_pattern("a2", "a1", "all", connection_type="parents"),
            graph,
            SearchConfig(max_steps=2),
        )

        self.assertIn(("a2", "a1"), [result.memory_path for result in matches])

    def test_loop_false_records_revisit_mistake_in_beam_search(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("m", label="m", type="node")
        graph.add_edge("a", "m", type="N")
        graph.add_edge("m", "a", type="N")
        pattern = path_pattern("a", "a", start_type="node", end_type="node")
        pattern.remove_edge("x", "x")
        pattern.add_node("loop_edge", label="En", type="En")
        pattern.add_node("loop_false", label="False", type="loop")
        pattern.add_edge("x", "loop_edge", type="N")
        pattern.add_edge("loop_edge", "x", type="N")
        pattern.add_edge("loop_edge", "loop_false", type="N")

        result = beam_search(pattern, graph, SearchConfig(max_steps=5, beam_width=8))

        self.assertEqual(result.memory_path, ("a", "m", "a"))
        self.assertEqual(result.errors, (("edge", "m", "a", "loop_false"),))
        self.assertLess(result.score, 1.0)

    def test_en_count_node_bounds_x_loop(self) -> None:
        pattern = path_pattern("1", "2")
        pattern.remove_edge("x", "x")
        pattern.add_node("loop_edge", label="En", type="En")
        pattern.add_node("limit", label="<3", type="$N")
        pattern.add_edge("x", "loop_edge", type="N")
        pattern.add_edge("loop_edge", "x", type="N")
        pattern.add_edge("loop_edge", "limit", type="N")
        ok_graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("m0", "0", "obs"),
                ("m1", "1", "obs"),
                ("m2", "3", "act"),
                ("a2", "2", "act"),
            ]
        )
        too_long_graph = graph_from_rows(
            [
                ("a1", "1", "act"),
                ("m0", "0", "obs"),
                ("m1", "1", "obs"),
                ("m2", "3", "act"),
                ("m3", "0", "obs"),
                ("a2", "2", "act"),
            ]
        )

        self.assertEqual(exact_search(pattern, ok_graph, SearchConfig(max_steps=5)).score, 1.0)
        self.assertLess(exact_search(pattern, too_long_graph, SearchConfig(max_steps=6)).score, 1.0)

    def test_en_all_children_links_takes_whole_outgoing_layer(self) -> None:
        graph = nx.MultiDiGraph()
        for node in ["a", "b", "m", "c"]:
            graph.add_node(node, label=node, type="node")
        graph.add_edge("a", "b", type="N")
        graph.add_edge("a", "m", type="N")
        graph.add_edge("b", "c", type="N")
        graph.add_edge("m", "c", type="N")
        pattern = path_pattern("a", "c", start_type="node", end_type="node")
        pattern.remove_edge("x", "x")
        pattern.add_node("layer", label="all children links", type="En")
        pattern.add_edge("x", "layer", type="N")
        pattern.add_edge("layer", "x", type="N")

        matches = exact_search_all(pattern, graph, SearchConfig(max_steps=4))

        self.assertIn(("a", "b", "m", "c"), [result.memory_path for result in matches])


class GeneratedLibrarySearchTest(unittest.TestCase):
    def test_exact_search_covers_saved_generated_library(self) -> None:
        library = load_library(Path(__file__).with_name("library_200.pt"))

        for record in library:
            with self.subTest(record=record["id"]):
                pattern = graph_from_data(record["pattern"])
                memory = graph_from_data(record["sample"])
                result = exact_search(pattern, memory, SearchConfig(max_steps=memory.number_of_nodes()))

                self.assertEqual(result.score, 1.0)
                self.assertEqual(len(result.memory_path), memory.number_of_nodes())

    def test_single_wildcard_loop_exact_search_covers_saved_generated_library(self) -> None:
        library = load_library(Path(__file__).with_name("library_200.pt"))
        pattern = wildcard_loop_pattern()

        for record in library:
            with self.subTest(record=record["id"]):
                memory = graph_from_data(record["sample"])
                result = exact_search(pattern, memory, SearchConfig(max_steps=memory.number_of_nodes()))

                self.assertEqual(result.score, 1.0)
                self.assertEqual(len(result.memory_path), memory.number_of_nodes())


if __name__ == "__main__":
    unittest.main()
