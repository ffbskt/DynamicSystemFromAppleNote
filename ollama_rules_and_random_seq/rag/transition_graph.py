from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ACTIONS = [0, 1, 2, 3]
START_OBS = 0


def memory_to_transition_graph(memory: dict[str, Any], *, start_obs: int = START_OBS) -> dict[str, Any]:
    """Build full graph from all memory using transition key (from_obs, to_obs, act)."""
    graph: dict[str, Any] = {
        "nodes": {},
        "edges": {},
        "meta": {
            "kind": "transition_graph_v1",
            "edge_key": ["from_obs", "to_obs", "act"],
            "total_energy": memory.get("total_energy"),
            "open_states": memory.get("open_states", []),
            "novelty_rew": memory.get("novelty_rew", 0),
        },
    }
    last_obs_by_game: dict[int, Any] = {}

    for event in memory.get("events", []):
        game = int(event.get("n_game", 0))
        if "error" in event:
            continue
        if "act" not in event or "obs" not in event:
            continue

        from_obs = start_obs if int(event.get("n_step", 0)) == 0 else last_obs_by_game.get(game, start_obs)
        to_obs = event["obs"]
        act = int(event["act"])
        _add_obs_node(graph, from_obs)
        _add_obs_node(graph, to_obs)
        _add_transition_edge(graph, from_obs=from_obs, to_obs=to_obs, act=act, event=event)
        last_obs_by_game[game] = to_obs
        if event.get("done"):
            last_obs_by_game.pop(game, None)

    _refresh_obs_stats(graph)
    return graph


def context_by_obs(graph: dict[str, Any], current_obs: Any) -> dict[str, Any]:
    """Return only neighbor context for current_obs, while graph itself remains full."""
    obs_key = _obs_key(current_obs)
    outgoing = []
    incoming = []
    tried_actions = set()

    for edge in graph.get("edges", {}).values():
        if str(edge["from_obs"]) == str(current_obs):
            outgoing.append(edge)
            tried_actions.add(int(edge["act"]))
        if str(edge["to_obs"]) == str(current_obs):
            incoming.append(edge)

    return {
        "current_obs": current_obs,
        "current_node": graph.get("nodes", {}).get(obs_key, {"id": obs_key, "obs": current_obs, "seen_count": 0}),
        "outgoing": sorted(outgoing, key=_edge_sort_key),
        "incoming": sorted(incoming, key=_edge_sort_key),
        "untried_actions": [action for action in ACTIONS if action not in tried_actions],
    }


def graph_to_memory_events(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Recover original env events from transition edges, ordered by first-seen event index."""
    events: list[dict[str, Any]] = []
    for edge in graph.get("edges", {}).values():
        events.extend(edge.get("events", []))
    return sorted(events, key=lambda event: (int(event.get("_event_index", 0)), int(event.get("n_game", 0)), int(event.get("n_step", 0))))


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _add_obs_node(graph: dict[str, Any], obs: Any) -> None:
    key = _obs_key(obs)
    graph["nodes"].setdefault(
        key,
        {
            "id": key,
            "type": "obs",
            "obs": obs,
            "seen_count": 0,
            "actions_tried": [],
            "actions_untried": list(ACTIONS),
            "best_rew_seen": 0.0,
            "terminal_seen": False,
        },
    )


def _add_transition_edge(graph: dict[str, Any], *, from_obs: Any, to_obs: Any, act: int, event: dict[str, Any]) -> None:
    key = _edge_key(from_obs, to_obs, act)
    edge = graph["edges"].setdefault(
        key,
        {
            "id": key,
            "type": "transition",
            "from_obs": from_obs,
            "to_obs": to_obs,
            "act": act,
            "count": 0,
            "rew_values": [],
            "best_rew": 0.0,
            "done_count": 0,
            "terminal_zero": False,
            "first_event_id": event.get("id"),
            "last_event_id": event.get("id"),
            "games": [],
            "steps": [],
            "events": [],
        },
    )
    stored_event = dict(event)
    stored_event["_event_index"] = sum(len(item.get("events", [])) for item in graph["edges"].values())
    edge["count"] += 1
    edge["last_event_id"] = event.get("id")
    edge["rew_values"].append(float(event.get("rew", 0.0)))
    edge["best_rew"] = max(edge["best_rew"], float(event.get("rew", 0.0)))
    if event.get("done"):
        edge["done_count"] += 1
    edge["terminal_zero"] = edge["done_count"] > 0 and edge["best_rew"] <= 0
    if event.get("n_game") not in edge["games"]:
        edge["games"].append(event.get("n_game"))
    edge["steps"].append(event.get("n_step"))
    edge["events"].append(stored_event)


def _refresh_obs_stats(graph: dict[str, Any]) -> None:
    for node in graph["nodes"].values():
        obs = node["obs"]
        incoming = [edge for edge in graph["edges"].values() if str(edge["to_obs"]) == str(obs)]
        outgoing = [edge for edge in graph["edges"].values() if str(edge["from_obs"]) == str(obs)]
        tried = sorted({int(edge["act"]) for edge in outgoing})
        node["seen_count"] = sum(edge["count"] for edge in incoming)
        node["actions_tried"] = tried
        node["actions_untried"] = [action for action in ACTIONS if action not in tried]
        node["best_rew_seen"] = max([0.0] + [edge["best_rew"] for edge in incoming + outgoing])
        node["terminal_seen"] = any(edge["done_count"] > 0 for edge in incoming)


def _obs_key(obs: Any) -> str:
    return f"obs:{obs}"


def _edge_key(from_obs: Any, to_obs: Any, act: int) -> str:
    return f"edge:{from_obs}->{to_obs}:act:{act}"


def _edge_sort_key(edge: dict[str, Any]) -> tuple[int, str, str]:
    return (int(edge["act"]), str(edge["from_obs"]), str(edge["to_obs"]))
