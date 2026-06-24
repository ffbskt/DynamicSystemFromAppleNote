from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Readme_examples.examples.node_type_examples import (  # noqa: E402
    aggregation_pattern_example,
    ordinary_node_example,
    transform_template_example,
)


class NodeTypeExamplesTest(unittest.TestCase):
    def test_ordinary_node_example_executes(self) -> None:
        result = ordinary_node_example()

        self.assertEqual(result["data"]["label"], "obs0")
        self.assertEqual(result["data"]["type"], "node")
        self.assertEqual(result["data"]["role"], "observation")

    def test_ep_ea_aggregation_example_executes(self) -> None:
        result = aggregation_pattern_example()
        model = result["model"]

        self.assertEqual(len(result["ep_nodes"]), 1)
        self.assertEqual(len(result["ea_nodes"]), 2)
        self.assertEqual(len(result["match_edges"]), 2)
        for ea_node in result["ea_nodes"]:
            self.assertEqual(model.G_base.nodes[ea_node]["type"], "$Ea")
            self.assertTrue(model.G_base.has_edge(ea_node, result["pattern_id"]))

    def test_etr_transform_example_executes(self) -> None:
        result = transform_template_example()
        model = result["model"]

        self.assertEqual(model.G_base.nodes[result["etr_id"]]["type"], "$Etr")
        self.assertEqual(result["output_labels"], ["c"])
        self.assertTrue(model.G_base.has_edge(result["current_node"], result["pattern_node"]))
        self.assertEqual(model.G_base.edges[result["current_node"], result["pattern_node"]]["type"], "M")


if __name__ == "__main__":
    unittest.main()
