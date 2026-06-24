from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from run_graph import DemoRuntime, build_registry
from steppy_graph_agent.default_graph import build_default_execution_graph
from steppy_graph_agent.execution_engine import ExecutionEngine


BASE_DIR = Path(__file__).resolve().parent


def short(value: Any, limit: int = 900) -> str:
    text = json.dumps(value, indent=2, sort_keys=True)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... <truncated>"


def result_nodes_for_function(storage, function_node_id: str) -> list[tuple[str, dict[str, Any]]]:
    results = []
    for _, edge in storage.outgoing(function_node_id, "output_of"):
        target = edge["target"]
        results.append((target, storage.node(target)))
    return results


def run_manual_steps(*, steps: int, action: int, output_path: Path) -> None:
    runtime = DemoRuntime()
    storage = build_default_execution_graph()
    registry = build_registry(runtime, deterministic_action=action)
    engine = ExecutionEngine(storage, registry)
    start_node_id = "0"

    print("=" * 80)
    print(f"Manual Run_8 graph execution")
    print(f"requested_steps={steps}, deterministic_action={action}")
    print(f"start_node={start_node_id}, output={output_path}")
    print("=" * 80)

    for step_index in range(steps):
        print(f"\nGLOBAL STEP {step_index + 1}/{steps}")
        print(f"before: energy={runtime.energy.energy}, env_obs={runtime.last_env_result['observation']}, done={runtime.done}")

        current = start_node_id
        local_function_index = 0
        while True:
            next_node_id = engine.next_control_node(current)
            if next_node_id is None or next_node_id == start_node_id:
                break
            current = next_node_id
            node = storage.node(current)
            if node.get("type") != "function":
                continue

            local_function_index += 1
            print(f"\n  {local_function_index}. execute node {current}: {node['label']} -> {node['function']}")
            output = engine.run_node(current, context={"manual_step": step_index + 1})
            result_id = output["node_id"]
            result = storage.node(result_id)
            print(f"     result node {result_id}: type={result.get('type')} label={result.get('label')}")
            print(short(result.get("body")))

        print(f"\nafter: energy={runtime.energy.energy}, memory_size={runtime.energy.memory_size}, env_obs={runtime.last_env_result['observation']}, reward={runtime.last_env_result['reward']}, done={runtime.done}")
        if runtime.done:
            print("env done=true; CounterEnv stays finished for this demo runtime, continuing still shows graph accumulation.")

    storage.save(output_path)
    print("\n" + "=" * 80)
    print(f"Saved full memory/execution graph: {output_path}")
    print(f"nodes={len(storage.graph['nodes_collection'])}, edges={len(storage.graph['edges_collection'])}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Run_8 graph manually and print every node output.")
    parser.add_argument("--steps", type=int, default=2, help="How many global graph cycles to run.")
    parser.add_argument("--action", type=int, default=3, choices=[0, 1, 2, 3], help="Deterministic demo action used instead of Ollama.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output graph JSON. Default: runs/manual_step_<steps>_graph.json",
    )
    args = parser.parse_args()

    output = args.output or BASE_DIR / "runs" / f"manual_step_{args.steps}_graph.json"
    run_manual_steps(steps=args.steps, action=args.action, output_path=output)


if __name__ == "__main__":
    main()

