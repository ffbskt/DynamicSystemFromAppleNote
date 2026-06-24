from __future__ import annotations

import unittest

from steppy_graph_agent.graph_storage import GraphStorage
from steppy_graph_agent.verifier import Verifier


class VerifierTest(unittest.TestCase):
    def test_env_action_checks_energy_and_legality(self) -> None:
        verifier = Verifier(GraphStorage())
        self.assertEqual(verifier.verify_env_action(2, [0, 1, 2, 3], 1), (True, "ok"))
        self.assertFalse(verifier.verify_env_action(7, [0, 1, 2, 3], 1)[0])
        self.assertFalse(verifier.verify_env_action(2, [0, 1, 2, 3], 0)[0])

    def test_memory_patch_protects_start(self) -> None:
        storage = GraphStorage()
        start = storage.add_node(type="start", label="$S")
        verifier = Verifier(storage)
        ok, message = verifier.verify_memory_patch({"deprecate_nodes": [start]})
        self.assertFalse(ok)
        self.assertIn("protected", message)


if __name__ == "__main__":
    unittest.main()

