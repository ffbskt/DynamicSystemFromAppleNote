import unittest

from model import Model


class TestModel(unittest.TestCase):
    def test_input_to_en_graph_keeps_all_nodes_in_nc(self):
        model = Model()

        base = model.input(obs="o1", act="a1", reward="r1", done=False)
        self.assertEqual(base.number_of_nodes(), 4)
        self.assertEqual(base.number_of_edges(), 3)

        base_types = [base.nodes[n]["type"] for n in base.nodes]
        base_labels = [base.nodes[n]["label"] for n in base.nodes]
        self.assertEqual(base_types, ["obs", "act", "rew", "done"])
        self.assertEqual(base_labels, ["o1", "a1", "r1", "False"])

        en_graph = model.to_en_graph(save_tl=False)

        en_nodes = [n for n, d in en_graph.nodes(data=True) if d.get("type") == "EN"]
        self.assertEqual(len(en_nodes), 15)

        for node in en_graph.nodes:
            self.assertIn(node, model.NC.nodes_collection)

        for en_node in en_nodes:
            self.assertEqual(en_graph.in_degree(en_node), 1)
            self.assertEqual(en_graph.out_degree(en_node), 1)

        expected_property_types = {"obs", "act", "rew", "done", "o1", "a1", "r1", "False"}
        property_labels = {
            data["label"]
            for _, data in en_graph.nodes(data=True)
            if data.get("type") in {"type", "label"}
        }
        self.assertTrue(expected_property_types.issubset(property_labels))
        for i in model.NC.nodes_collection:
            print(i, model.NC.nodes_collection[i])


if __name__ == "__main__":
    unittest.main()
