from __future__ import annotations

import unittest

from steppy_graph_agent.agent_registry import AgentRegistry
from steppy_graph_agent.default_graph import build_default_execution_graph
from steppy_graph_agent.env_adapter import CounterEnv, EnvAdapter
from steppy_graph_agent.evaluator_manager import EvaluatorManager
from steppy_graph_agent.execution_engine import ExecutionEngine
from steppy_graph_agent.graph_storage import GraphStorage


class EnvEvaluatorExecutionTest(unittest.TestCase):
    def test_env_adapter_counter_env(self) -> None:
        adapter = EnvAdapter(CounterEnv())
        self.assertEqual(adapter.legal_actions(), [0, 1, 2, 3])
        self.assertEqual(adapter.reset()["observation"], 0)
        result = adapter.step(3)
        self.assertTrue(result["done"])
        self.assertEqual(result["reward"], 1.0)

    def test_evaluator_stores_local_score(self) -> None:
        storage = GraphStorage()
        action = storage.add_node(type="agent_action", label="a=1")
        eval_id = EvaluatorManager(storage).store_evaluation(
            agent="rl_evaluator",
            target_node_id=action,
            score=0.25,
            message="ok",
        )
        self.assertEqual(storage.node(eval_id)["local_only"], True)
        self.assertEqual(storage.outgoing(eval_id, "evaluated")[0][1]["target"], action)

    def test_execution_engine_runs_function_chain(self) -> None:
        storage = build_default_execution_graph()
        registry = AgentRegistry()

        def stub(context, graph):
            return {"type": "result", "label": "stub", "body": {"ok": True}}

        for _, node in storage.nodes_by_type("function"):
            registry.register(node["function"], stub)

        engine = ExecutionEngine(storage, registry)
        outputs = engine.run_from("0", max_nodes=3)
        self.assertEqual(len(outputs), 3)
        self.assertGreater(len(storage.nodes_by_type("result")), 0)


if __name__ == "__main__":
    unittest.main()

