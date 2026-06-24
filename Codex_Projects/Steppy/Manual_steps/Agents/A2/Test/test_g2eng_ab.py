from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import networkx as nx


PROJECT_DIR = Path(__file__).resolve().parents[3]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Agents.A2.Transformation import g2eng


BASE_DIR = Path(__file__).resolve().parent
VISUALIZER_PATH = PROJECT_DIR / "3d_visualizer.py"
AB_G2ENG_HTML = BASE_DIR / "ab_g2eng_manual_3d.html"


def load_3d_visualizer():
    spec = importlib.util.spec_from_file_location("graph_3d_visualizer", VISUALIZER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load visualizer from {VISUALIZER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_ab_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("a", type="A", label="a")
    graph.add_node("b", type="B", label="b")
    graph.add_edge("a", "b", type="F")
    return graph


def make_manual_ab_g2eng_graph() -> nx.DiGraph:
    graph = make_ab_graph()
    graph.add_node("func:g2eng", type="func", label="g2eng")
    graph.add_node(
        "$T:g2eng:0",
        type="$T",
        label="g2eng",
        func="func:g2eng",
        source="a",
        target="b",
    )
    graph.add_node(
        "$E:g2eng:0",
        type="$E",
        label="g2eng",
        func="func:g2eng",
        transform="$T:g2eng:0",
        source="a",
        target="b",
    )
    graph.add_node("a':0", type="A", label="a", origin="a")
    graph.add_node("b':0", type="B", label="b", origin="b")
    graph.add_node(
        "NE:0",
        type="NE",
        label="NE",
        original_source="a",
        original_target="b",
        original_edge_type="F",
    )

    graph.add_edge("a", "$T:g2eng:0", type="Tr")
    graph.add_edge("b", "$T:g2eng:0", type="Tr")
    graph.add_edge("$T:g2eng:0", "$E:g2eng:0", type="T")
    graph.add_edge("$E:g2eng:0", "func:g2eng", type="T")
    graph.add_edge("$T:g2eng:0", "a':0", type="Tr", role="source_copy")
    graph.add_edge("$T:g2eng:0", "b':0", type="Tr", role="target_copy")
    graph.add_edge("a", "a':0", type="Tr", role="copy")
    graph.add_edge("b", "b':0", type="Tr", role="copy")
    graph.add_edge("a':0", "NE:0", type="F")
    graph.add_edge("NE:0", "b':0", type="F")
    return graph


def graph_signature(graph: nx.DiGraph):
    nodes = {
        str(node): tuple(sorted((str(key), str(value)) for key, value in data.items()))
        for node, data in graph.nodes(data=True)
    }
    edges = {
        (
            str(source),
            str(target),
            tuple(sorted((str(key), str(value)) for key, value in data.items())),
        )
        for source, target, data in graph.edges(data=True)
    }
    return nodes, edges


class G2EngABTests(unittest.TestCase):
    def test_manual_ab_g2eng_shape(self):
        graph = make_manual_ab_g2eng_graph()
        self.assertEqual(graph.number_of_nodes(), 8)
        self.assertEqual(graph.number_of_edges(), 11)
        self.assertEqual(
            {
                (source, target, data.get("type"))
                for source, target, data in graph.edges(data=True)
            },
            {
                ("a", "b", "F"),
                ("a", "$T:g2eng:0", "Tr"),
                ("b", "$T:g2eng:0", "Tr"),
                ("$T:g2eng:0", "$E:g2eng:0", "T"),
                ("$E:g2eng:0", "func:g2eng", "T"),
                ("$T:g2eng:0", "a':0", "Tr"),
                ("$T:g2eng:0", "b':0", "Tr"),
                ("a", "a':0", "Tr"),
                ("b", "b':0", "Tr"),
                ("a':0", "NE:0", "F"),
                ("NE:0", "b':0", "F"),
            },
        )

    def test_g2eng_ab_equals_manual_graph_and_writes_3d_html(self):
        actual = g2eng(make_ab_graph())
        expected = make_manual_ab_g2eng_graph()
        self.assertEqual(graph_signature(actual), graph_signature(expected))

        visualizer = load_3d_visualizer()
        visualizer.visualize_graph_3d(
            actual,
            AB_G2ENG_HTML,
            title="manual a-b g2eng",
        )
        self.assertTrue(AB_G2ENG_HTML.exists())


if __name__ == "__main__":
    unittest.main()
    test_g2eng_ab_equals_manual_graph_and_writes_3d_html()
