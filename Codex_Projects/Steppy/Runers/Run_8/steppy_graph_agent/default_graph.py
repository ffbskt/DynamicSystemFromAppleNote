from __future__ import annotations

from .graph_storage import GraphStorage


def build_default_execution_graph() -> GraphStorage:
    storage = GraphStorage()
    start = storage.add_node(type="start", label="$S")
    observe = storage.add_node(type="function", label="$observe_context", function="observe_context")
    planner = storage.add_node(type="function", label="$upper_planner", function="upper_planner")
    rl_prompt = storage.add_node(type="function", label="$build_rl_prompt", function="build_rl_prompt")
    rl_action = storage.add_node(type="function", label="$rl_action_agent", function="rl_action_agent")
    parse = storage.add_node(type="function", label="$parse_env_action", function="parse_env_action")
    verify = storage.add_node(type="function", label="$verify_env_action", function="verify_env_action")
    env = storage.add_node(type="function", label="$env_step", function="env_step")
    eval_node = storage.add_node(type="function", label="$rl_evaluator", function="rl_evaluator")
    store = storage.add_node(type="function", label="$store_transition", function="store_transition")
    energy = storage.add_node(type="function", label="$update_energy", function="update_energy")

    chain = [start, observe, planner, rl_prompt, rl_action, parse, verify, env, eval_node, store, energy, start]
    for source, target in zip(chain, chain[1:]):
        storage.add_edge(source, target, type="control_next")
    return storage

