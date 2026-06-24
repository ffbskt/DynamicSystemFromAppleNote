from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from steppy_graph_agent.agent_registry import AgentRegistry
from steppy_graph_agent.default_graph import build_default_execution_graph
from steppy_graph_agent.energy_manager import EnergyManager, EnergyState
from steppy_graph_agent.env_adapter import CounterEnv, EnvAdapter
from steppy_graph_agent.evaluator_manager import EvaluatorManager
from steppy_graph_agent.execution_engine import ExecutionEngine
from steppy_graph_agent.memory_manager import MemoryManager
from steppy_graph_agent.parser import parse_env_action
from steppy_graph_agent.prompt_builder import PromptBuilder
from steppy_graph_agent.retriever import Retriever
from steppy_graph_agent.verifier import Verifier


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "runs" / "demo_graph.json"


class DemoRuntime:
    def __init__(self) -> None:
        self.env = EnvAdapter(CounterEnv())
        self.env.reset()
        self.energy = EnergyState(energy=100)
        self.last_prompt = ""
        self.last_llm_output = ""
        self.last_action: int | None = None
        self.last_env_result: dict[str, Any] = {"observation": 0, "reward": 0.0, "done": False, "info": {}}
        self.done = False


def build_registry(runtime: DemoRuntime, *, deterministic_action: int = 3) -> AgentRegistry:
    registry = AgentRegistry()
    prompts = PromptBuilder()

    def observe_context(context: dict[str, Any], storage) -> dict[str, Any]:
        body = {
            "context_type": "upper_level",
            "energy": runtime.energy.energy,
            "memory_size": runtime.energy.memory_size,
            "step": runtime.energy.step,
            "legal_actions": runtime.env.legal_actions(),
            "last_env_result": runtime.last_env_result,
        }
        return {"type": "context", "label": "$observe_context.result", "body": body}

    def upper_planner(context: dict[str, Any], storage) -> dict[str, Any]:
        body = {
            "rl_subgoal": "Reach counter state >= 3 for reward.",
            "rl_strategy_prediction": "Choose the highest legal action unless memory says it caused failure.",
            "memory_subgoal": "Keep compact rules from recent action-observation-reward transitions.",
            "recommended_memory_ops": [{"op": "summarize_last_steps", "target": "last_3_steps", "reason": "small reusable rule"}],
            "expected_steps": {"rl_steps": 1, "memory_steps": 0},
            "risk": "Demo runtime uses deterministic stub decisions.",
            "success_criteria": "Reward 1.0 and done=true.",
        }
        return {"type": "planner_output", "label": "$upper_planner.result", "body": body}

    def build_rl_prompt(context: dict[str, Any], storage) -> dict[str, Any]:
        retriever = Retriever(storage)
        payload = {
            "energy": runtime.energy.energy,
            "memory_size": runtime.energy.memory_size,
            "legal_actions": runtime.env.legal_actions(),
            "last_3_steps": retriever.recent_steps(3),
            "active_memory": retriever.active_memory(5),
            "last_env_result": runtime.last_env_result,
        }
        runtime.last_prompt = prompts.rl_action(payload)
        return {"type": "prompt", "label": "$rl_prompt", "body": runtime.last_prompt}

    def rl_action_agent(context: dict[str, Any], storage) -> dict[str, Any]:
        # The real version calls Ollama here. This demo is deterministic for tests/offline runs.
        runtime.last_llm_output = json.dumps(
            {
                "action_type": "env_action",
                "action": deterministic_action,
                "confidence": 0.9,
                "reason": "CounterEnv gives reward when state reaches 3.",
                "used_memory_node_ids": [],
            }
        )
        return {"type": "llm_output", "label": "$rl_action_agent.output", "body": runtime.last_llm_output}

    def parse_action(context: dict[str, Any], storage) -> dict[str, Any]:
        parsed = parse_env_action(runtime.last_llm_output, runtime.env.legal_actions())
        runtime.last_action = parsed["action"]
        return {"type": "agent_action", "label": f"action={runtime.last_action}", "body": parsed}

    def verify_action(context: dict[str, Any], storage) -> dict[str, Any]:
        ok, message = Verifier(storage).verify_env_action(
            runtime.last_action if runtime.last_action is not None else -1,
            runtime.env.legal_actions(),
            runtime.energy.energy,
        )
        return {"type": "verification", "label": message, "body": {"ok": ok, "message": message}}

    def env_step(context: dict[str, Any], storage) -> dict[str, Any]:
        if runtime.last_action is None:
            raise ValueError("last_action is missing")
        runtime.last_env_result = runtime.env.step(runtime.last_action)
        runtime.done = bool(runtime.last_env_result["done"])
        return {"type": "env_observation", "label": f"obs={runtime.last_env_result['observation']}", "body": runtime.last_env_result}

    def rl_evaluator(context: dict[str, Any], storage) -> dict[str, Any]:
        score = 1.0 if runtime.last_env_result["reward"] > 0 else 0.1
        action_nodes = storage.nodes_by_type("agent_action")
        target = action_nodes[-1][0] if action_nodes else "0"
        EvaluatorManager(storage).store_evaluation(
            agent="rl_evaluator",
            target_node_id=target,
            score=score,
            message="Reward reached." if score == 1.0 else "No reward yet.",
        )
        return {"type": "evaluation_summary", "label": f"rl_score={score}", "body": {"local_score": score}}

    def store_transition(context: dict[str, Any], storage) -> dict[str, Any]:
        step_id = storage.add_node(
            type="step",
            label=f"step {runtime.energy.step}",
            index=runtime.energy.step,
            action=runtime.last_action,
            observation=runtime.last_env_result["observation"],
            reward=runtime.last_env_result["reward"],
            done=runtime.last_env_result["done"],
        )
        MemoryManager(storage).apply_patch(
            {
                "create_nodes": [
                    {
                        "type": "memory_item",
                        "label": f"transition step {runtime.energy.step}",
                        "body": f"a={runtime.last_action}, o={runtime.last_env_result['observation']}, r={runtime.last_env_result['reward']}, d={runtime.last_env_result['done']}",
                        "score": runtime.last_env_result["reward"],
                    }
                ],
                "create_edges": [],
                "deprecate_nodes": [],
            },
            source_action_node_id=step_id,
        )
        return {"type": "stored_transition", "label": f"stored step {runtime.energy.step}", "body": {"step_node_id": step_id}}

    def update_energy(context: dict[str, Any], storage) -> dict[str, Any]:
        active_text = MemoryManager(storage).active_memory_text()
        runtime.energy = EnergyManager().update(
            runtime.energy,
            action_kind="env_action",
            env_reward=runtime.last_env_result["reward"],
            active_memory_text=active_text,
        )
        return {
            "type": "energy",
            "label": str(runtime.energy.energy),
            "body": {
                "energy": runtime.energy.energy,
                "memory_size": runtime.energy.memory_size,
                "step": runtime.energy.step,
            },
        }

    registry.register("observe_context", observe_context)
    registry.register("upper_planner", upper_planner)
    registry.register("build_rl_prompt", build_rl_prompt)
    registry.register("rl_action_agent", rl_action_agent)
    registry.register("parse_env_action", parse_action)
    registry.register("verify_env_action", verify_action)
    registry.register("env_step", env_step)
    registry.register("rl_evaluator", rl_evaluator)
    registry.register("store_transition", store_transition)
    registry.register("update_energy", update_energy)
    return registry


def main() -> None:
    runtime = DemoRuntime()
    storage = build_default_execution_graph()
    engine = ExecutionEngine(storage, build_registry(runtime))
    engine.run_from("0", max_nodes=10)
    storage.save(OUTPUT_PATH)
    print(f"Saved demo graph: {OUTPUT_PATH}")
    print(f"Energy: {runtime.energy.energy}, observation: {runtime.last_env_result['observation']}, reward: {runtime.last_env_result['reward']}")


if __name__ == "__main__":
    main()
