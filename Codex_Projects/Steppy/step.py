from pathlib import Path
import json
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig")))

import gymnasium as gym
import matplotlib
import networkx as nx
from networkx.readwrite import json_graph

from model import NodeCollection

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POINTER = ["$S"]
BASE_DIR = Path(__file__).resolve().parent


def add_node(graph, nc, node_data):
    node_id = nc.add_new_node(dict(node_data))
    graph.add_node(node_id, **dict(node_data))
    return node_id


def action2graph(action):
    data_graph = nx.DiGraph()
    data_graph.add_node(0, type="act", label=str(action))
    return data_graph


def obs2graph(reward, done, observation):
    data_graph = nx.DiGraph()
    data_graph.add_node(0, type="rew", label=str(float(reward)))
    data_graph.add_node(1, type="done", label=str(done))
    data_graph.add_node(2, type="obs", label=str(observation))
    data_graph.add_edge(0, 1, type="F")
    data_graph.add_edge(1, 2, type="F")
    return data_graph


def get_action(env, _previous_value=None): #add to get action graph argument, we will choose
    action = env.action_space.sample()
    return action, action2graph(action)


def step_env(env, action):
    step_result = env.step(action)
    if len(step_result) == 5:
        observation, reward, terminated, truncated, _info = step_result
        done = terminated or truncated
    else:
        observation, reward, done, _info = step_result
    return observation, obs2graph(reward, done, observation)


def add_data(graph, function_node_id, value, data_graph):
    nc = graph.graph["nc"]
    old_to_new = {}

    for data_node, node_data in data_graph.nodes(data=True):
        old_to_new[data_node] = add_node(graph, nc, node_data)

    first_node = old_to_new[next(iter(data_graph.nodes))]
    graph.add_edge(graph.graph["last_node_id"], first_node, type="F", weight=1.0)

    for source, target, edge_data in data_graph.edges(data=True):
        graph.add_edge(old_to_new[source], old_to_new[target], **edge_data)

    e_node = add_node(graph, nc, {"type": "$E", "label": "$E"})
    graph.add_edge(function_node_id, e_node, type="R")

    for new_node in old_to_new.values():
        graph.add_edge(e_node, new_node, type="R")

    graph.graph["last_node_id"] = old_to_new[list(data_graph.nodes)[-1]]
    graph.graph["values"][function_node_id] = value


def add_start(graph, nc, env):
    action_node_id = add_node(
        graph,
        nc,
        {"type": "function", "label": "$action", "function": get_action},
    )
    env_node_id = add_node(
        graph,
        nc,
        {"type": "function", "label": "$env", "function": step_env},
    )
    start_node_id = add_node(graph, nc, {"type": "start", "label": "$S"})

    graph.add_edge(start_node_id, action_node_id, type="P")
    graph.add_edge(action_node_id, env_node_id, type="P")
    graph.add_edge(env_node_id, start_node_id, type="P")

    graph.graph["env"] = env
    graph.graph["nc"] = nc
    graph.graph["last_node_id"] = start_node_id
    graph.graph["values"] = {}
    POINTER[0] = start_node_id
    return start_node_id


def next_pointer_node(graph, node_id):
    for neighbor in graph.successors(node_id):
        if graph.edges[node_id, neighbor].get("type") == "P":
            return neighbor
    return node_id


def run_function(graph, node_id, previous_node_id):
    node_data = graph.nodes[node_id]
    function = node_data.get("function")
    if function is None:
        return None

    previous_value = graph.graph["values"].get(previous_node_id)
    value, data_graph = function(graph.graph["env"], previous_value)
    add_data(graph, node_id, value, data_graph)
    return value


def go_pointer(graph, pointer_index):
    previous_node_id = POINTER[pointer_index]
    next_node_id = next_pointer_node(graph, previous_node_id)
    POINTER[pointer_index] = next_node_id
    value = run_function(graph, next_node_id, previous_node_id)
    return previous_node_id, next_node_id, value


def move_pointer(graph):
    moves = []
    for pointer_index in range(len(POINTER)):
        moves.append(go_pointer(graph, pointer_index))
    return moves


def reset_env(env):
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        return reset_result
    return reset_result, {}


def save_graph(graph, output_path):
    pos = nx.spring_layout(graph, seed=7)
    labels = {node_id: data["label"] for node_id, data in graph.nodes(data=True)}

    plt.figure(figsize=(8, 4))
    nx.draw(
        graph,
        pos,
        labels=labels,
        with_labels=True,
        node_color="lightblue",
        node_size=1800,
    )
    edge_labels = nx.get_edge_attributes(graph, "type")
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels)

    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def json_safe(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if callable(value):
        return getattr(value, "__name__", str(value))
    if isinstance(value, NodeCollection):
        return {"nodes_collection": json_safe(value.nodes_collection)}
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def graph_to_json_string(graph):
    serializable_graph = nx.DiGraph()

    serializable_graph.graph.update(json_safe(graph.graph))
    for node_id, node_data in graph.nodes(data=True):
        serializable_graph.add_node(node_id, **json_safe(node_data))
    for source, target, edge_data in graph.edges(data=True):
        serializable_graph.add_edge(source, target, **json_safe(edge_data))

    return json.dumps(json_graph.node_link_data(serializable_graph), indent=2)


def save_graph_json(graph, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(graph_to_json_string(graph), encoding="utf-8")


def main():
    env = gym.make("FrozenLake-v1")
    reset_observation, reset_info = reset_env(env)

    graph = nx.DiGraph()
    nc = NodeCollection()
    start_node_id = add_start(graph, nc, env)

    moves = []
    for _ in range(30):
        moves.extend(move_pointer(graph))

    save_graph(graph, BASE_DIR / "outputs" / "step_graph_pointer.png")
    save_graph_json(graph, BASE_DIR / "g_agent" / "graph.json")

    print("Reset observation:", reset_observation)
    print("Reset info:", reset_info)
    print("Start node id:", start_node_id)
    print("POINTER:", POINTER)
    print("Moves:", moves)
    print("Control nodes:", {n: d for n, d in graph.nodes(data=True) if d["label"].startswith("$")})
    print("E nodes:", {n: d for n, d in graph.nodes(data=True) if d["type"] == "$E"})
    print("R edges:", [(u, v) for u, v, d in graph.edges(data=True) if d.get("type") == "R"])
    print("NC nodes:", nc.nodes_collection)

    env.close()


if __name__ == "__main__":
    main()
