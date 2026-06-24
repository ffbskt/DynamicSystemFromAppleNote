from __future__ import annotations

import unittest

from path_v2 import count_all_generations, generate_all, generate_random, path_pattern


class GenerationTest(unittest.TestCase):
    def test_generate_all_unpacks_x_loop_into_bounded_paths(self) -> None:
        pattern = path_pattern("1", "2")

        generated = generate_all(pattern, window=6)

        self.assertEqual(count_all_generations(pattern, window=6).count, 4)
        self.assertEqual([len(item.path) for item in generated], [3, 4, 5, 6])
        self.assertEqual(
            [
                [generated_graph.graph.nodes[node]["label"] for node in generated_graph.path]
                for generated_graph in generated
            ],
            [
                ["1", "$X0", "2"],
                ["1", "$X0", "$X1", "2"],
                ["1", "$X0", "$X1", "$X2", "2"],
                ["1", "$X0", "$X1", "$X2", "$X3", "2"],
            ],
        )

    def test_generate_all_keeps_mapping_edges(self) -> None:
        generated = generate_all(path_pattern("1", "2"), window=4)

        first = generated[0]
        gp_edges = [
            data["type"]
            for _, _, data in first.graph.edges(data=True)
            if data.get("role") == "Gp"
        ]

        self.assertEqual(gp_edges, ["Gp_0", "Gp_0", "Gp_0"])

    def test_generate_all_refuses_too_many_variants(self) -> None:
        pattern = path_pattern("1", "2")

        with self.assertRaises(ValueError):
            count_all_generations(pattern, window=3000, max_limit=2000)

    def test_generate_random_returns_10_to_20_generated_nodes_with_branches(self) -> None:
        pattern = path_pattern("1", "2")

        generated = generate_random(pattern, samples=5, node_min=10, node_max=20, seed=7, branch_probability=0.5)

        self.assertEqual(len(generated), 5)
        for item in generated:
            generated_nodes = [
                node
                for node, data in item.graph.nodes(data=True)
                if data.get("role") == "generated"
            ]
            self.assertGreaterEqual(len(generated_nodes), 10)
            self.assertLessEqual(len(generated_nodes), 20)
            self.assertEqual(len(item.path), len(generated_nodes))
            self.assertTrue(
                any(data.get("role") == "generated_random" for _, _, data in item.graph.edges(data=True))
            )

    def test_generate_random_uses_loop_policy_for_back_edges(self) -> None:
        pattern = path_pattern("1", "2")

        generated = generate_random(pattern, samples=1, node_min=10, node_max=10, seed=3, branch_probability=1.0)[0]

        self.assertTrue(
            any(data.get("role") == "generated_random_loop" for _, _, data in generated.graph.edges(data=True))
        )

    def test_generate_random_loop_false_prevents_back_edges(self) -> None:
        pattern = path_pattern("1", "2")
        pattern.remove_edge("x", "x")
        pattern.add_node("loop_edge", label="En", type="En")
        pattern.add_node("loop_false", label="False", type="loop")
        pattern.add_edge("x", "loop_edge", type="N")
        pattern.add_edge("loop_edge", "x", type="N")
        pattern.add_edge("loop_edge", "loop_false", type="N")

        generated = generate_random(pattern, samples=1, node_min=10, node_max=10, seed=3, branch_probability=1.0)[0]

        self.assertFalse(
            any(data.get("role") == "generated_random_loop" for _, _, data in generated.graph.edges(data=True))
        )


if __name__ == "__main__":
    unittest.main()
