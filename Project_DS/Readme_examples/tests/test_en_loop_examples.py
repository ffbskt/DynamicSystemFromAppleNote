from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Readme_examples.examples.en_loop_examples import (  # noqa: E402
    CONNECTION_TYPES,
    LOOP_FLAGS,
    MAX_NUM_OPTIONS,
    EnLoopOption,
    all_loop_options,
    build_en_loop_pattern,
    evaluate_en_loop,
    example_memory_graph,
    loop_family_example,
)


class EnLoopExamplesTest(unittest.TestCase):
    def test_all_loop_options_cover_documented_cross_product(self) -> None:
        options = all_loop_options()

        self.assertEqual(len(options), len(LOOP_FLAGS) * len(CONNECTION_TYPES) * len(MAX_NUM_OPTIONS))
        self.assertIn(EnLoopOption(max_num="all", connection_type="children", loop=True), options)
        self.assertIn(EnLoopOption(max_num="=2", connection_type="links", loop=False), options)

    def test_build_en_loop_pattern_stores_options_as_nodes(self) -> None:
        pattern = build_en_loop_pattern(EnLoopOption(max_num="=2", connection_type="parents", loop=False))

        self.assertEqual(pattern.nodes["En"]["type"], "En")
        self.assertEqual(pattern.nodes["max_num"]["label"], "=2")
        self.assertEqual(pattern.nodes["connection_type"]["label"], "parents")
        self.assertEqual(pattern.nodes["loop"]["label"], "False")
        self.assertEqual(pattern.edges["En", "max_num"]["role"], "max_num")

    def test_evaluate_loop_children_all_and_n(self) -> None:
        graph = example_memory_graph()

        all_children = evaluate_en_loop(graph, "a", EnLoopOption(max_num="all", connection_type="children"))
        two_children = evaluate_en_loop(graph, "a", EnLoopOption(max_num=2, connection_type="children"))

        self.assertEqual(all_children.matches, ("b", "c", "d"))
        self.assertEqual(all_children.mistakes, ())
        self.assertEqual(two_children.matches, ("b", "c"))
        self.assertEqual(two_children.mistakes, ("d",))

    def test_evaluate_loop_parent_links_and_loop_false(self) -> None:
        graph = example_memory_graph()

        parents = evaluate_en_loop(graph, "a", EnLoopOption(max_num="all", connection_type="parents"))
        no_loop = evaluate_en_loop(graph, "a", EnLoopOption(max_num="all", connection_type="links", loop=False))

        self.assertEqual(parents.matches, ("p",))
        self.assertEqual(no_loop.matches, ("b",))
        self.assertEqual(no_loop.mistakes, ("c", "d", "p"))
        self.assertLess(no_loop.score, 1.0)

    def test_loop_family_example_executes(self) -> None:
        result = loop_family_example()

        self.assertEqual(len(result["evaluations"]), 4)
        self.assertEqual(len(result["patterns"]), 4)


if __name__ == "__main__":
    unittest.main()
