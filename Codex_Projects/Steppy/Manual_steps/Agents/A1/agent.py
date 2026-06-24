from collections import Counter
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph

from utils import G_SPACE_PATH, load_graph, load_json, save_json


BASE_DIR = Path(__file__).resolve().parent
LOCAL_G_SPACE_PATH = BASE_DIR / "local_g_space"
LOCAL_LOG_HISTORY_PATH = BASE_DIR / "local_log_history.json"


def _event_patterns(G):
    patterns = []
    for obs_node, obs_data in G.nodes(data=True):
        if obs_data.get("type") != "obs":
            continue
        for act_node in G.successors(obs_node):
            act_data = G.nodes[act_node]
            if act_data.get("type") != "act":
                continue
            for rew_node in G.successors(act_node):
                rew_data = G.nodes[rew_node]
                if rew_data.get("type") != "rew":
                    continue
                for done_node in G.successors(rew_node):
                    done_data = G.nodes[done_node]
                    if done_data.get("type") == "done":
                        patterns.append((
                            obs_data.get("label"),
                            act_data.get("label"),
                            rew_data.get("label"),
                            done_data.get("label"),
                        ))
    return patterns


def compress_space(g_space_path=G_SPACE_PATH, local_g_space_path=LOCAL_G_SPACE_PATH):
    G = load_graph(g_space_path)
    counts = Counter(_event_patterns(G))
    H = nx.DiGraph()
    for i, ((obs, action, reward, done), count) in enumerate(counts.most_common()):
        node = f"pattern_{i}"
        H.add_node(
            node,
            type="pattern",
            label=f"obs={obs}, action={action}, reward={reward}, done={done}",
            obs=obs,
            action=action,
            reward=reward,
            done=done,
            count=count,
        )
    save_json(local_g_space_path, json_graph.node_link_data(H, edges="links"))
    return H


def recover_space2log(local_g_space_path=LOCAL_G_SPACE_PATH, local_log_path=LOCAL_LOG_HISTORY_PATH):
    data = load_json(local_g_space_path, None)
    if data is None:
        H = compress_space()
    else:
        H = json_graph.node_link_graph(data, edges="links")
    lines = []
    for _, item in sorted(H.nodes(data=True), key=lambda n: -n[1].get("count", 0)):
        lines.append(
            f"repeat={item['count']}: observation={item['obs']} -> "
            f"action={item['action']}, reward={item['reward']}, done={item['done']}"
        )
    save_json(local_log_path, lines)
    return lines


def get_prompt(task, prompt, event, limit=1000):
    compress_space()
    local_lines = recover_space2log()
    obs = event.split("observation=")[-1].split(",")[0].strip()
    useful = [line for line in local_lines if f"observation={obs} " in line][:5]
    useful += [line for line in local_lines if line not in useful][:5]
    compressed_memory = "\n".join(useful)
    return task + "\nCompressed repeated graph patterns:\n" + compressed_memory + "\n" + prompt[-limit:] + event + "\naction?"
