from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any


ACTIONS = (0, 1, 2, 3)
ACTION_NAMES = {"0": "L", "1": "Down", "2": "R", "3": "U"}


@dataclass
class ActionGraph:
    """Small weighted action graph used by the current agent/runtime loop."""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    pointer: str | None = None
    rng: random.Random = field(default_factory=random.Random)

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "pointer": self.pointer}


@dataclass
class MemoryGraph:
    """Standard memory graph for env events: act -> obs -> rew -> done."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    last_action_id: str | None = None
    last_event_end_id: str | None = None
    current_obs: int = 0
    previous_done: bool = False
    step: int = 0
    game: int = 1

    def add_node(self, label: Any, type: str, **attrs: Any) -> dict[str, Any]:
        node = {
            "id": f"m:{len(self.nodes)}",
            "label": str(label),
            "type": type,
            **attrs,
        }
        self.nodes.append(node)
        return node

    def add_edge(self, source: str, target: str, type: str = "N", **attrs: Any) -> None:
        self.edges.append({"from": source, "to": target, "type": type, **attrs})

    def summary(self) -> dict[str, Any]:
        obs_values = [int(node["label"]) for node in self.nodes if node["type"] == "obs"]
        reward_values = [float(node["label"]) for node in self.nodes if node["type"] == "rew"]
        done_values = [node["label"] == "True" for node in self.nodes if node["type"] == "done"]
        action_values = [int(node["label"]) for node in self.nodes if node["type"] == "act"]
        return {
            "actions": len(action_values),
            "events": len(obs_values),
            "games": self.game,
            "open_states": sorted(set(obs_values)),
            "open_state_count": len(set(obs_values)),
            "terminal_count": sum(done_values),
            "total_reward": sum(reward_values),
            "action_counts": {str(action): action_values.count(action) for action in sorted(set(action_values))},
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "state": {
                "last_action_id": self.last_action_id,
                "last_event_end_id": self.last_event_end_id,
                "current_obs": self.current_obs,
                "previous_done": self.previous_done,
                "step": self.step,
                "game": self.game,
            },
        }


def generate_x_loop_graph(
    rng: random.Random,
    *,
    w_continue: float = 0.7,
    w_stop: float = 0.3,
    max_steps: int = 5,
) -> dict[str, Any]:
    """Pointer-walk the `$X<loop>` pattern and materialise its `$Etr` template."""
    pattern_nodes, pattern_edges = _build_x_loop_pattern(
        w_continue=w_continue, w_stop=w_stop, max_steps=max_steps
    )

    etr_nodes: list[dict[str, Any]] = [
        {"id": "x:0", "label": "$X", "type": "$X", "index": 0}
    ]
    step_edges: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    loop_count = 0
    while True:
        if loop_count >= max_steps:
            trace.append({"step": loop_count, "decision": "exit", "cause": "max_steps"})
            break

        total = w_continue + w_stop
        if total <= 0:
            trace.append({"step": loop_count, "decision": "exit", "cause": "zero_weights"})
            break

        if rng.random() * total < w_continue:
            next_index = loop_count + 1
            etr_nodes.append(
                {"id": f"x:{next_index}", "label": "$X", "type": "$X", "index": next_index}
            )
            step_edges.append(
                {
                    "from": f"x:{loop_count}",
                    "to": f"x:{next_index}",
                    "type": "N",
                    "role": "step",
                    "weight": 1.0,
                    "step": loop_count,
                }
            )
            trace.append(
                {
                    "step": loop_count,
                    "decision": "loop",
                    "from": f"x:{loop_count}",
                    "to": f"x:{next_index}",
                }
            )
            loop_count += 1
        else:
            trace.append({"step": loop_count, "decision": "exit", "cause": "sampled"})
            break

    glue_edges: list[dict[str, Any]] = []
    for pos in etr_nodes:
        glue_edges.append(
            {"from": pos["id"], "to": "p:x", "type": "M", "role": "glue_etr_to_pattern"}
        )
        glue_edges.append(
            {"from": "p:x", "to": pos["id"], "type": "Tr", "role": "transport_pattern_to_etr"}
        )

    return {
        "pattern_nodes": pattern_nodes,
        "pattern_edges": pattern_edges,
        "etr_nodes": etr_nodes,
        "etr_edges": step_edges + glue_edges,
        "policy": {
            "w_continue": w_continue,
            "w_stop": w_stop,
            "max_steps": max_steps,
        },
        "trace": trace,
    }


def _build_x_loop_pattern(
    *, w_continue: float, w_stop: float, max_steps: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [
        {"id": "p:x", "label": "$X", "type": "$X"},
        {
            "id": "p:en",
            "label": "En",
            "type": "En",
            "loop": True,
            "count_bound": max_steps,
        },
        {"id": "p:end", "label": "end", "type": "end"},
    ]
    edges = [
        {"from": "p:x", "to": "p:en", "type": "N", "role": "loop", "weight": w_continue},
        {"from": "p:en", "to": "p:x", "type": "N", "role": "return"},
        {"from": "p:x", "to": "p:end", "type": "N", "role": "exit", "weight": w_stop},
    ]
    return nodes, edges


def insert_actions(
    x_graph: dict[str, Any],
    rng: random.Random,
    *,
    actions: tuple[int, ...] = ACTIONS,
) -> ActionGraph:
    """Replace every `$X` node in an `$Etr` template with one action option."""
    etr_nodes = x_graph["etr_nodes"]
    step_edges = [edge for edge in x_graph["etr_edges"] if edge.get("role") == "step"]

    id_map = {node["id"]: f"a:{index}" for index, node in enumerate(etr_nodes)}
    nodes = []
    for node in etr_nodes:
        action = rng.choice(actions)
        nodes.append(
            {
                "id": id_map[node["id"]],
                "label": str(action),
                "type": "act_option",
                "template_id": node["id"],
            }
        )

    edges = [
        {
            "from": id_map[edge["from"]],
            "to": id_map[edge["to"]],
            "type": edge.get("type", "N"),
            "weight": float(edge.get("weight", 1.0)),
            "template_from": edge["from"],
            "template_to": edge["to"],
            "role": edge.get("role"),
        }
        for edge in step_edges
    ]
    return ActionGraph(nodes=nodes, edges=edges, pointer=None, rng=random.Random(rng.randrange(2**32)))


def get_next_action(action_graph: ActionGraph, pointer: str | None = None) -> dict[str, Any]:
    """Choose the next action by weighted walk and move the action graph pointer."""
    source = action_graph.pointer if pointer is None else pointer
    if source is None:
        selected = action_graph.nodes[0]
    else:
        outgoing = [
            edge
            for edge in action_graph.edges
            if edge["from"] == source and float(edge.get("weight", 0.0)) > 0
        ]
        if not outgoing:
            selected = action_graph.nodes[0]
        else:
            total = sum(float(edge["weight"]) for edge in outgoing)
            point = action_graph.rng.random() * total
            upto = 0.0
            chosen = outgoing[-1]
            for edge in outgoing:
                upto += float(edge["weight"])
                if point <= upto:
                    chosen = edge
                    break
            selected = next(node for node in action_graph.nodes if node["id"] == chosen["to"])

    action_graph.pointer = selected["id"]
    return {"label": selected["label"], "type": "act", "source_option_id": selected["id"]}


def add_next_action_standard(memory_graph: MemoryGraph, action_node: dict[str, Any]) -> dict[str, Any]:
    """Append an action node and connect it from the previous observation."""
    memory_action = memory_graph.add_node(
        action_node["label"],
        "act",
        game=memory_graph.game,
        step=memory_graph.step,
        source_option_id=action_node.get("source_option_id"),
    )
    if memory_graph.last_event_end_id is not None:
        memory_graph.add_edge(memory_graph.last_event_end_id, memory_action["id"], "N", role="next_action")
    memory_graph.last_action_id = memory_action["id"]
    return memory_action


def env_step(memory_graph: MemoryGraph) -> dict[str, Any]:
    """Run the default 4x4 env from the latest memory action."""
    if memory_graph.last_action_id is None:
        raise ValueError("env_step requires an action already added to memory")

    if memory_graph.previous_done:
        memory_graph.current_obs = 0
        memory_graph.previous_done = False
        memory_graph.game += 1

    action_node = next(node for node in memory_graph.nodes if node["id"] == memory_graph.last_action_id)
    action = int(action_node["label"])
    row, col = divmod(memory_graph.current_obs, 4)
    if action == 0:
        col = max(0, col - 1)
    elif action == 1:
        row = min(3, row + 1)
    elif action == 2:
        col = min(3, col + 1)
    elif action == 3:
        row = max(0, row - 1)
    else:
        raise ValueError(f"illegal action: {action}")

    obs = row * 4 + col
    done = obs in {5, 7, 11, 12, 15}
    reward = 1.0 if obs == 15 else 0.0
    return {
        "nodes": [
            {"label": str(obs), "type": "obs", "game": memory_graph.game, "step": memory_graph.step},
            {"label": str(reward), "type": "rew", "game": memory_graph.game, "step": memory_graph.step},
            {"label": str(done), "type": "done", "game": memory_graph.game, "step": memory_graph.step},
        ],
        "edges": [
            {"from": "obs", "to": "rew", "type": "N", "role": "obs_rew"},
            {"from": "rew", "to": "done", "type": "N", "role": "rew_done"},
        ],
    }


def add_next_event_standard(memory_graph: MemoryGraph, env_output: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Append the standard event below the latest action: `act -> obs -> rew -> done`."""
    if memory_graph.last_action_id is None:
        raise ValueError("add_next_event_standard requires an action already added to memory")

    obs_data, rew_data, done_data = env_output["nodes"]
    obs_node = memory_graph.add_node(obs_data["label"], obs_data["type"], game=obs_data["game"], step=obs_data["step"])
    rew_node = memory_graph.add_node(rew_data["label"], rew_data["type"], game=rew_data["game"], step=rew_data["step"])
    done_node = memory_graph.add_node(done_data["label"], done_data["type"], game=done_data["game"], step=done_data["step"])

    memory_graph.add_edge(memory_graph.last_action_id, obs_node["id"], "N", role="act_obs")
    memory_graph.add_edge(obs_node["id"], rew_node["id"], "N", role="obs_rew")
    memory_graph.add_edge(rew_node["id"], done_node["id"], "N", role="rew_done")

    memory_graph.current_obs = int(obs_node["label"])
    memory_graph.previous_done = done_node["label"] == "True"
    memory_graph.last_event_end_id = obs_node["id"]
    memory_graph.step += 1
    return {"obs": obs_node, "rew": rew_node, "done": done_node}


def run_action_graph(action_graph: ActionGraph, *, steps: int = 20) -> tuple[MemoryGraph, float]:
    """Walk an action graph through the default env and return standard memory."""
    memory_graph = MemoryGraph()
    start = time.perf_counter()
    for _ in range(steps):
        action = get_next_action(action_graph)
        add_next_action_standard(memory_graph, action)
        output = env_step(memory_graph)
        add_next_event_standard(memory_graph, output)
    return memory_graph, time.perf_counter() - start


def edge_label_list(graph: dict[str, Any]) -> list[str]:
    """Format graph edges with endpoint labels for compact examples."""
    if "etr_nodes" in graph:
        nodes = [*graph.get("pattern_nodes", []), *graph["etr_nodes"]]
        edges = [edge for edge in graph["etr_edges"] if edge.get("role") == "step"]
    else:
        nodes = graph["nodes"]
        edges = graph["edges"]
    labels = {node["id"]: node["label"] for node in nodes}
    return [
        f'{edge["from"]}({labels[edge["from"]]}) -> {edge["to"]}({labels[edge["to"]]})'
        for edge in edges
    ]


