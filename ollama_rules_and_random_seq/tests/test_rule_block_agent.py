from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from frozen_lake_ollama.agents import RuleBlockAgent, StepContext
from frozen_lake_ollama.memory import EnergyState, EventMemory
from frozen_lake_ollama.ollama_client import OllamaResult
from frozen_lake_ollama.resources import RagResource


class RuleFakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> OllamaResult:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        payload = json.loads(messages[1]["content"])
        if "rule" not in payload:
            choose_line = next(line for line in payload["trace"] if line.startswith("R5 DONE CHOOSE "))
            content = json.dumps({"trace": payload["trace"], "action": int(choose_line.split()[-1])})
            return OllamaResult(content=content, elapsed_sec=0.0, raw={"done_reason": "stop", "eval_count": 1})

        return OllamaResult(
            content=json.dumps({"lines": payload["allowed_lines"]}),
            elapsed_sec=0.0,
            raw={"done_reason": "stop", "eval_count": 1},
        )


class RuleBlockAgentTests(unittest.TestCase):
    def test_rule_agent_runs_blocks_and_final_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            client = RuleFakeClient()
            actions_log: list[dict[str, Any]] = []
            agent = RuleBlockAgent(
                client=client,  # type: ignore[arg-type]
                rag=RagResource(checkpoint_memory=None, graph_path=temp_path / "graph.json"),
                actions_log=actions_log,
                timeout=3,
                seed=10,
            )

            decision = agent.get_action(
                StepContext(
                    memory=EventMemory(),
                    energy=EnergyState(total=9),
                    game=1,
                    step=0,
                    observation=0,
                )
            )

        self.assertTrue(decision.ok)
        self.assertEqual(decision.action, 0)
        self.assertEqual(len(client.calls), 6)
        self.assertEqual(len(actions_log), 1)
        self.assertEqual(len(actions_log[0]["rule_calls"]), 6)
        self.assertEqual(actions_log[0]["rule_memory"]["facts"][-1], "R5 DONE CHOOSE 0")


if __name__ == "__main__":
    unittest.main()
