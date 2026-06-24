from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model import Model
from aggregation import aggregate_existing_nodes
from function_node import apply_function


GENERATE_NEXT_ACTION = r'''
def generate_next_action(input_subgraph):
    import networkx as nx

    action_pointer = None
    pointer_target = None
    for node_id, data in input_subgraph.nodes(data=True):
        if data.get("type") == "pointer" and data.get("role") == "action":
            action_pointer = node_id
            break
    if action_pointer is None:
        raise ValueError("missing action pointer")

    for _, target, data in input_subgraph.out_edges(action_pointer, data=True):
        if data.get("type") == "P":
            pointer_target = target
            break
    if pointer_target is None:
        raise ValueError("action pointer has no target")

    source_type = input_subgraph.nodes[pointer_target].get("type")
    if source_type == "$S":
        edge_type = "A"
        reason = "from_start_pointer"
    elif source_type == "action_option":
        edge_type = "NEXT_ACTION"
        reason = "from_last_action_pointer"
    else:
        raise ValueError("action pointer target must be $S or action_option")

    weighted_edges = []
    for _, target, data in input_subgraph.out_edges(pointer_target, data=True):
        if data.get("type") == edge_type and input_subgraph.nodes[target].get("type") == "action_option":
            weighted_edges.append((float(data.get("weight", 1.0)), target))
    if not weighted_edges:
        raise ValueError("no action choices from action pointer target")

    max_weight = max(weight for weight, _ in weighted_edges)
    selected_targets = sorted(
        target
        for weight, target in weighted_edges
        if weight == max_weight and weight > 0
    )
    if not selected_targets:
        raise ValueError("no positive action choice")

    selected = selected_targets[0]
    action = int(input_subgraph.nodes[selected]["label"])
    output = nx.DiGraph()
    output.add_node(
        "generated_action",
        label=str(action),
        type="act",
        source="generate_next_action",
        selected_option_label=str(action),
        reason=reason,
    )
    return output
'''


FROZEN_LAKE_STEP = r'''
def frozen_lake_step(input_subgraph):
    import networkx as nx

    width = 4
    holes = {5, 7, 11, 12}
    goal = 15

    generated_actions = []
    observations = []
    memory_actions = []
    for node_id, data in input_subgraph.nodes(data=True):
        node_type = data.get("type")
        if node_type == "act":
            if data.get("source") == "generate_next_action":
                generated_actions.append((node_id, int(data["label"])))
            elif "step" in data:
                memory_actions.append((int(data["step"]), int(data["label"])))
        elif node_type == "obs":
            observations.append((int(data.get("step", -1)), int(data["label"])))

    if not generated_actions:
        raise ValueError("missing generated action")

    action = generated_actions[-1][1]
    step = len(memory_actions)
    obs = sorted(observations)[-1][1] if observations else 0

    row, col = divmod(obs, width)
    if action == 0:
        col = max(0, col - 1)
    elif action == 1:
        row = min(width - 1, row + 1)
    elif action == 2:
        col = min(width - 1, col + 1)
    elif action == 3:
        row = max(0, row - 1)
    else:
        raise ValueError("illegal action")

    next_obs = row * width + col
    done = next_obs == goal or next_obs in holes
    reward = 1.0 if next_obs == goal else 0.0

    output = nx.DiGraph()
    output.add_node("env_act", label=str(action), type="act", step=step, source="frozen_lake_step")
    output.add_node("env_obs", label=str(next_obs), type="obs", step=step)
    output.add_node("env_rew", label=str(reward), type="rew", step=step)
    output.add_node("env_done", label=str(done), type="done", step=step)
    output.add_edge("env_act", "env_obs", type="M")
    output.add_edge("env_obs", "env_rew", type="M")
    output.add_edge("env_rew", "env_done", type="M")
    return output
'''


IS_DONE = r'''
def is_done(input_subgraph):
    import networkx as nx

    done_nodes = []
    for node_id, data in input_subgraph.nodes(data=True):
        if data.get("type") == "done":
            done_nodes.append((int(data.get("step", -1)), str(data.get("label")), node_id))
    if not done_nodes:
        done_value = False
        step = -1
    else:
        step, label, _node_id = sorted(done_nodes)[-1]
        done_value = label == "True"

    output = nx.DiGraph()
    output.add_node(
        "done_status",
        label=str(done_value),
        type="done_status",
        step=step,
        source="is_done",
        reset_action_pointer=str(done_value),
    )
    return output
'''


DUMMY_FUNCTION = r'''
def dummy_call(input_subgraph):
    import networkx as nx

    function_labels = sorted(
        data.get("label")
        for _, data in input_subgraph.nodes(data=True)
        if data.get("type") == "func"
    )
    label = function_labels[0] if function_labels else "unknown"
    output = nx.DiGraph()
    output.add_node("called", label=label, type="call_marker")
    return output
'''


def build_function(model: Model, function_name: str, execution_str: str) -> int:
    pattern = nx.DiGraph()
    pattern.add_node("input", label="$Input", type="$X")
    pattern_id = model.add_pattern(pattern)
    return model.add_function(function_name, execution_str, pattern_id)


def build_action_function(model: Model) -> int:
    return build_function(model, "generate_next_action", GENERATE_NEXT_ACTION)


def build_env_function(model: Model) -> int:
    return build_function(model, "frozen_lake_step", FROZEN_LAKE_STEP)


def build_done_function(model: Model) -> int:
    return build_function(model, "is_done", IS_DONE)


def build_action_graph(model: Model) -> dict[str, object]:
    start = model.add_node("$S", "$S")
    action_nodes = {}
    for action in range(4):
        node = model.add_node(action, "action_option", order=action)
        action_nodes[action] = node
        model.add_edge(start, node, type="A", weight=1.0 if action == 0 else 0.0)
    for action, node in action_nodes.items():
        model.add_edge(node, action_nodes[(action + 1) % 4], type="NEXT_ACTION", weight=1.0)
    return {"start": start, "actions": action_nodes, "nodes": [start, *action_nodes.values()]}


def add_pointer(model: Model, label: str, role: str, target: int, attached_functions: list[int] | None = None) -> int:
    pointer = model.add_node(label, "pointer", role=role)
    move_pointer(model, pointer, target)
    for function_id in attached_functions or []:
        model.add_edge(pointer, function_id, type="PF", role=role)
    return pointer


def move_pointer(model: Model, pointer: int, target: int) -> None:
    for _, old_target, data in list(model.G_base.out_edges(pointer, data=True)):
        if data.get("type") == "P":
            model.G_base.remove_edge(pointer, old_target)
    model.G_base.add_edge(pointer, target, type="P")
    model.G_current = model.G_base.copy()


def pointer_target(model: Model, pointer: int) -> int:
    targets = [
        target
        for _, target, data in model.G_base.out_edges(pointer, data=True)
        if data.get("type") == "P"
    ]
    if len(targets) != 1:
        raise ValueError(f"pointer must have exactly one P edge, got {targets}")
    return targets[0]


def build_control_triangle(model: Model, action_function: int, env_function: int, done_function: int) -> int:
    model.add_edge(action_function, env_function, type="NEXT_FUNC", weight=1.0)
    model.add_edge(env_function, done_function, type="NEXT_FUNC", weight=1.0)
    model.add_edge(done_function, action_function, type="NEXT_FUNC", weight=1.0)
    return add_pointer(model, "CONTROL_PTR", "control", action_function)


def move_control_pointer(model: Model, control_pointer: int) -> int:
    current = pointer_target(model, control_pointer)
    next_functions = [
        target
        for _, target, data in model.G_base.out_edges(current, data=True)
        if data.get("type") == "NEXT_FUNC" and data.get("weight", 1.0) > 0
    ]
    if len(next_functions) != 1:
        raise ValueError("control function graph must have one positive NEXT_FUNC edge")
    move_pointer(model, control_pointer, next_functions[0])
    return next_functions[0]


def latest_output_aggregation(model: Model, function_id: int) -> int:
    output_aggregations = [
        target
        for _, target, data in model.G_base.out_edges(function_id, data=True)
        if data.get("type") == "O"
    ]
    if not output_aggregations:
        raise ValueError("function has no output aggregation")
    return output_aggregations[-1]


def nodes_in_aggregation(model: Model, aggregation: int, node_type: str | None = None) -> list[int]:
    return [
        node
        for node in model.G_base.predecessors(aggregation)
        if model.G_base.edges[node, aggregation].get("type") == "T"
        and (node_type is None or model.G_base.nodes[node].get("type") == node_type)
    ]


def get_output_nodes(model: Model, function_id: int, node_type: str | None = None) -> list[int]:
    nodes = []
    for _, aggregation, data in model.G_base.out_edges(function_id, data=True):
        if data.get("type") == "O":
            nodes.extend(nodes_in_aggregation(model, aggregation, node_type))
    return nodes


def last_output_node(model: Model, function_id: int, node_type: str) -> int:
    aggregation = latest_output_aggregation(model, function_id)
    nodes = nodes_in_aggregation(model, aggregation, node_type)
    if not nodes:
        raise ValueError(f"latest output has no {node_type} node")
    return nodes[-1]


def action_graph_nodes(action_graph: dict[str, object]) -> list[int]:
    return list(action_graph["nodes"])  # type: ignore[arg-type]


def memory_nodes(model: Model) -> list[int]:
    return [
        node
        for node, data in model.G_base.nodes(data=True)
        if data.get("type") in {"act", "obs", "rew", "done"}
    ]


def output_action_label(model: Model, function_id: int) -> str:
    return str(model.G_base.nodes[last_output_node(model, function_id, "act")]["label"])


def make_input(model: Model, nodes: list[int]) -> int:
    return aggregate_existing_nodes(model, nodes)


def run_graph_function(model: Model, function_id: int, nodes: list[int]) -> int:
    input_ea = make_input(model, nodes)
    apply_function(model, function_id=function_id, input_subgraph_aggregation_ids=[input_ea])
    return input_ea


def input_output_ea_pair(model: Model, input_ea: int) -> tuple[int, int]:
    outputs = [
        target
        for _, target, data in model.G_base.out_edges(input_ea, data=True)
        if data.get("type") == "F"
    ]
    if len(outputs) != 1:
        raise ValueError("input aggregation must have exactly one F output")
    return input_ea, outputs[0]


def commit_action_output(model: Model, action_function: int, action_pointer: int, action_graph: dict[str, object]) -> int:
    action_node = last_output_node(model, action_function, "act")
    action = int(model.G_base.nodes[action_node]["label"])
    action_options: dict[int, int] = action_graph["actions"]  # type: ignore[assignment]
    move_pointer(model, action_pointer, action_options[action])
    return action_node


def commit_env_output(model: Model, env_function: int, memory_end_pointer: int) -> list[int]:
    output_ea = latest_output_aggregation(model, env_function)
    output_nodes = nodes_in_aggregation(model, output_ea)
    old_end = pointer_target(model, memory_end_pointer)
    act_nodes = [node for node in output_nodes if model.G_base.nodes[node].get("type") == "act"]
    done_nodes = [node for node in output_nodes if model.G_base.nodes[node].get("type") == "done"]
    if not act_nodes or not done_nodes:
        raise ValueError("env output must contain act and done nodes")
    model.G_base.add_edge(old_end, act_nodes[-1], type="MEM_NEXT")
    model.G_current = model.G_base.copy()
    return output_nodes


def apply_done_effects(
    model: Model,
    done_function: int,
    memory_end_pointer: int,
    action_pointer: int,
    action_start: int,
) -> None:
    done_nodes = memory_nodes_by_type(model, "done")
    if done_nodes:
        latest_done = sorted(done_nodes, key=lambda node: int(model.G_base.nodes[node].get("step", -1)))[-1]
        move_pointer(model, memory_end_pointer, latest_done)

    done_status = last_output_node(model, done_function, "done_status")
    if model.G_base.nodes[done_status]["label"] == "True":
        move_pointer(model, action_pointer, action_start)


def memory_nodes_by_type(model: Model, node_type: str) -> list[int]:
    return [
        node
        for node, data in model.G_base.nodes(data=True)
        if data.get("type") == node_type
    ]


def build_runtime() -> dict[str, object]:
    model = Model()
    action_graph = build_action_graph(model)
    action_function = build_action_function(model)
    env_function = build_env_function(model)
    done_function = build_done_function(model)
    action_pointer = add_pointer(
        model,
        "ACTION_PTR",
        "action",
        int(action_graph["start"]),
        attached_functions=[action_function, done_function],
    )
    memory_start = model.add_node("$M0", "memory_start")
    memory_pointer = add_pointer(
        model,
        "MEMORY_END_PTR",
        "memory_end",
        memory_start,
        attached_functions=[env_function, done_function, action_function],
    )
    control_pointer = build_control_triangle(model, action_function, env_function, done_function)
    return {
        "model": model,
        "action_graph": action_graph,
        "action_function": action_function,
        "env_function": env_function,
        "done_function": done_function,
        "action_pointer": action_pointer,
        "memory_pointer": memory_pointer,
        "control_pointer": control_pointer,
        "memory_start": memory_start,
    }


def run_one_step(runtime: dict[str, object]) -> dict[str, str]:
    model: Model = runtime["model"]  # type: ignore[assignment]
    action_graph: dict[str, object] = runtime["action_graph"]  # type: ignore[assignment]
    action_function = int(runtime["action_function"])
    env_function = int(runtime["env_function"])
    done_function = int(runtime["done_function"])
    action_pointer = int(runtime["action_pointer"])
    memory_pointer = int(runtime["memory_pointer"])

    run_graph_function(model, action_function, [*action_graph_nodes(action_graph), action_pointer, *memory_nodes(model)])
    action_node = commit_action_output(model, action_function, action_pointer, action_graph)

    run_graph_function(model, env_function, [action_node, *memory_nodes(model), memory_pointer])
    commit_env_output(model, env_function, memory_pointer)

    run_graph_function(model, done_function, [*memory_nodes(model), memory_pointer])
    apply_done_effects(model, done_function, memory_pointer, action_pointer, int(action_graph["start"]))

    return {
        "action": output_action_label(model, action_function),
        "obs": str(model.G_base.nodes[last_output_node(model, env_function, "obs")]["label"]),
        "done": str(model.G_base.nodes[last_output_node(model, env_function, "done")]["label"]),
    }


def main() -> None:
    runtime = build_runtime()
    for step in range(4):
        result = run_one_step(runtime)
        print(f"step={step} action={result['action']} obs={result['obs']} done={result['done']}")


if __name__ == "__main__":
    main()
