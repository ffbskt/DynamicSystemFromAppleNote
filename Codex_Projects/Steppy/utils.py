import json
from pathlib import Path

import networkx as nx
from networkx.readwrite import json_graph


BASE_DIR = Path(__file__).resolve().parent
LOG_HISTORY_PATH = BASE_DIR / "log_history.json"
G_SPACE_PATH = BASE_DIR / "g_space"


def load_json(path, default):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_log(entry, path=LOG_HISTORY_PATH):
    history = load_json(path, [])
    history.append(entry)
    save_json(path, history)


def load_graph(path=G_SPACE_PATH):
    data = load_json(path, None)
    if data is None:
        return nx.DiGraph()
    return json_graph.node_link_graph(data, edges="links")


def save_graph(graph, path=G_SPACE_PATH):
    save_json(path, json_graph.node_link_data(graph, edges="links"))
