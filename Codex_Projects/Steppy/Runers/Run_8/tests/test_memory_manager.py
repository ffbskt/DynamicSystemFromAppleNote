from __future__ import annotations

import unittest

from steppy_graph_agent.graph_storage import GraphStorage
from steppy_graph_agent.memory_manager import MemoryManager


class MemoryManagerTest(unittest.TestCase):
    def test_last_steps_sorted(self) -> None:
        storage = GraphStorage()
        storage.add_node(type="step", label="step 2", index=2, action=1)
        storage.add_node(type="step", label="step 1", index=1, action=0)
        manager = MemoryManager(storage)
        steps = manager.last_steps(1)
        self.assertEqual(steps[0]["index"], 2)

    def test_apply_patch_creates_and_deprecates(self) -> None:
        storage = GraphStorage()
        old = storage.add_node(type="memory_item", label="old", body="old body", active=True)
        action = storage.add_node(type="agent_action", label="memory action")
        manager = MemoryManager(storage)
        result = manager.apply_patch(
            {
                "create_nodes": [{"type": "memory_item", "label": "rule", "body": "new rule"}],
                "create_edges": [{"source": "memory_rule_new", "target": old, "type": "derived_from"}],
                "deprecate_nodes": [old],
            },
            source_action_node_id=action,
        )

        self.assertEqual(len(result["created_nodes"]), 1)
        self.assertFalse(storage.node(old)["active"])
        self.assertTrue(storage.node(result["created_nodes"][0])["active"])


if __name__ == "__main__":
    unittest.main()

