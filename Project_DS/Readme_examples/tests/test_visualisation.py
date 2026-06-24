from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Readme_examples.visualisation import (  # noqa: E402
    apply_square_layout,
    transformation_neighborhood_pos,
    transformation_neighborhood_view,
    visualize_transformation_neighborhood,
)


def transformation_example_graph() -> nx.DiGraph:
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
    return graph


class VisualisationTest(unittest.TestCase):
    def test_square_layout_sets_positions_by_type_columns(self) -> None:
        graph = nx.DiGraph()
        graph.add_node("act", label="1", type="act")
        graph.add_node("obs", label="0", type="obs")
        graph.add_edge("act", "obs", type="N", role="act_obs")

        pos = apply_square_layout(graph)

        self.assertEqual(pos["act"][0], 6.0)
        self.assertEqual(pos["obs"][0], 7.0)
        self.assertEqual(graph.nodes["act"]["pos"], pos["act"])

    def test_transformation_neighborhood_layout_quadrants(self) -> None:
        graph = transformation_example_graph()

        pos = transformation_neighborhood_pos(graph, 7)

        self.assertEqual(pos[2], (0.0, 1.0))
        self.assertEqual(pos[3], (-1.0, 1.0))
        self.assertEqual(pos[4], (1.0, 1.0))
        self.assertEqual(pos[7], (1.0, 0.0))
        self.assertEqual(pos[10], (0.0, 0.0))
        self.assertEqual(pos[11], (-1.0, 0.0))
        for node in [0, 1]:
            self.assertLess(pos[node][0], 0)
            self.assertGreater(pos[node][1], 1)
        for node in [12, 13]:
            self.assertLess(pos[node][0], 0)
            self.assertLess(pos[node][1], 0)

    def test_transformation_view_sets_pos_attributes(self) -> None:
        graph = transformation_example_graph()

        view = transformation_neighborhood_view(graph, 7)

        self.assertIn(7, view)
        self.assertTrue(all("pos" in data for _, data in view.nodes(data=True)))

    def test_visualize_transformation_neighborhood_writes_png(self) -> None:
        graph = transformation_example_graph()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "transformation.png"

            result = visualize_transformation_neighborhood(graph, 7, path)

            self.assertEqual(result, path)
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
