from __future__ import annotations

import random
from pathlib import Path
import tempfile
import unittest

import networkx as nx

from neighbour.generation import (
    LABELS,
    build_library,
    generate_sample_graph,
    graph_from_data,
    load_library,
    random_pattern_graph,
    save_library,
)


class NeighbourGenerationTest(unittest.TestCase):
    def test_random_pattern_has_three_to_six_labeled_nodes_cycle_and_weights(self) -> None:
        graph = random_pattern_graph(random.Random(3))
        data_nodes = [
            node
            for node, data in graph.nodes(data=True)
            if data["type"] == "pattern"
        ]

        self.assertGreaterEqual(len(data_nodes), 3)
        self.assertLessEqual(len(data_nodes), 6)
        self.assertTrue(all(graph.nodes[node]["label"] in LABELS for node in data_nodes))
        self.assertGreater(len(nx.find_cycle(graph)), 0)
        self.assertTrue(
            all(
                data.get("type") == "N" and 0.0 < float(data["weight"]) <= 1.0
                for _, _, data in graph.edges(data=True)
                if "weight" in data
            )
        )
        self.assertTrue(any(data.get("type") == "En" for _, data in graph.nodes(data=True)))
        self.assertTrue(any(data.get("type") == "max_num" for _, data in graph.nodes(data=True)))

    def test_generate_sample_graph_has_three_to_thirty_nodes_and_pattern_links(self) -> None:
        rng = random.Random(7)
        pattern = random_pattern_graph(rng)

        sample = generate_sample_graph(pattern, rng)

        self.assertGreaterEqual(sample.number_of_nodes(), 3)
        self.assertLessEqual(sample.number_of_nodes(), 30)
        self.assertEqual(sample.number_of_edges(), sample.number_of_nodes() - 1)
        for _, data in sample.nodes(data=True):
            self.assertEqual(data["type"], "memory")
            self.assertIn(data["label"], LABELS)
            self.assertIn(data["pattern_node"], pattern.nodes)
        for _, _, data in sample.edges(data=True):
            self.assertEqual(data["type"], "N")
            self.assertIn("weight", data)
            self.assertIn(data["pattern_source"], pattern.nodes)
            self.assertIn(data["pattern_target"], pattern.nodes)

    def test_build_library_creates_two_hundred_serializable_records(self) -> None:
        library = build_library(count=200, seed=11)

        self.assertEqual(len(library), 200)
        for index, record in enumerate(library):
            self.assertEqual(record["id"], index)
            pattern = graph_from_data(record["pattern"])
            sample = graph_from_data(record["sample"])
            data_nodes = [
                node
                for node, data in pattern.nodes(data=True)
                if data["type"] == "pattern"
            ]
            self.assertGreaterEqual(len(data_nodes), 3)
            self.assertLessEqual(len(data_nodes), 6)
            self.assertGreaterEqual(sample.number_of_nodes(), 3)
            self.assertLessEqual(sample.number_of_nodes(), 30)

    def test_save_and_load_library_pt_file(self) -> None:
        library = build_library(count=5, seed=13)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "library.pt"

            save_library(library, path)
            loaded = load_library(path)

        self.assertEqual(loaded, library)


if __name__ == "__main__":
    unittest.main()
