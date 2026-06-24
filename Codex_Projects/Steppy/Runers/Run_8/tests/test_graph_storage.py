from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from steppy_graph_agent.graph_storage import GraphStorage


class GraphStorageTest(unittest.TestCase):
    def test_add_node_edge_and_find_edges(self) -> None:
        storage = GraphStorage()
        a = storage.add_node(type="start", label="$S")
        b = storage.add_node(type="function", label="$env", function="step_env")
        edge = storage.add_edge(a, b, type="control_next")

        self.assertEqual(storage.node(a)["label"], "$S")
        self.assertEqual(storage.outgoing(a, "control_next")[0][0], edge)
        self.assertEqual(storage.incoming(b, "control_next")[0][0], edge)

    def test_create_version_deactivates_previous_node(self) -> None:
        storage = GraphStorage()
        old = storage.add_node(type="memory_item", label="old", body="abc", active=True)
        new = storage.create_version(old, type="memory_item", label="new", body="abcd")

        self.assertFalse(storage.node(old)["active"])
        self.assertTrue(storage.node(new)["active"])
        self.assertEqual(storage.outgoing(new, "previous_version")[0][1]["target"], old)

    def test_visibility_filter(self) -> None:
        storage = GraphStorage()
        public = storage.add_node(type="obs", label="1")
        hidden = storage.add_node(type="prompt", label="secret", hidden_from=["rl_action_agent"])

        visible = storage.visible_nodes_for("rl_action_agent")
        self.assertIn(public, visible)
        self.assertNotIn(hidden, visible)

    def test_save_and_load(self) -> None:
        storage = GraphStorage()
        storage.add_node(type="obs", label="1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.json"
            storage.save(path)
            loaded = GraphStorage.load(path)
        self.assertEqual(loaded.dump()["nodes_collection"], storage.dump()["nodes_collection"])


if __name__ == "__main__":
    unittest.main()

