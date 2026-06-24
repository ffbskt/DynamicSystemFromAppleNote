from __future__ import annotations

import unittest

from steppy_graph_agent.agent_registry import AgentRegistry


class AgentRegistryTest(unittest.TestCase):
    def test_register_and_get(self) -> None:
        registry = AgentRegistry()
        registry.register("x", lambda context, storage: "ok")
        self.assertEqual(registry.get("x")({}, None), "ok")

    def test_unknown_function_fails(self) -> None:
        registry = AgentRegistry()
        with self.assertRaises(KeyError):
            registry.get("missing")


if __name__ == "__main__":
    unittest.main()

