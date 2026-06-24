from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .json_utils import write_json
from .memory import EnergyState, EventMemory
from rag.transition_graph import context_by_obs, memory_to_transition_graph


@dataclass
class RagResource:
    checkpoint_memory: dict[str, Any] | None
    graph_path: Path

    def merged_memory(self, current_memory: EventMemory, energy: EnergyState) -> dict[str, Any]:
        current = current_memory.to_json(energy)
        if self.checkpoint_memory is None:
            return current
        return {
            "total_energy": current["total_energy"],
            "open_states": sorted(
                set(map(str, self.checkpoint_memory.get("open_states", []))) | set(map(str, current.get("open_states", []))),
                key=str,
            ),
            "novelty_rew": int(self.checkpoint_memory.get("novelty_rew", 0)) + int(current.get("novelty_rew", 0)),
            "events": list(self.checkpoint_memory.get("events", [])) + list(current.get("events", [])),
        }

    def save_merged_memory(self, *, memory_path: Path, current_memory: EventMemory, energy: EnergyState) -> dict[str, Any]:
        merged = self.merged_memory(current_memory, energy)
        write_json(memory_path, merged)
        return merged

    def build_graph(self, current_memory: EventMemory, energy: EnergyState) -> dict[str, Any]:
        return memory_to_transition_graph(self.merged_memory(current_memory, energy))

    def update_graph(
        self,
        *,
        current_memory: EventMemory,
        energy: EnergyState,
        current_obs: Any | None = None,
    ) -> dict[str, Any]:
        graph = self.build_graph(current_memory, energy)
        if current_obs is not None:
            graph["context_for_current_obs"] = context_by_obs(graph, current_obs)
        write_json(self.graph_path, graph)
        return graph

    def prompt_context(
        self,
        *,
        current_memory: EventMemory,
        energy: EnergyState,
        current_obs: Any,
        game: int,
        graph_image_path: Path | None = None,
    ) -> dict[str, Any]:
        graph = self.build_graph(current_memory, energy)
        if graph_image_path is not None:
            render_rag_graph_png(graph, current_obs=current_obs, output_path=graph_image_path)
        context = context_by_obs(graph, current_obs)
        return {
            "graph_image_explanation": "Nodes are observations. Edge label 'aN cM' means choose action N; memory has seen this transition M times. Red edges are terminal_zero holes. The yellow node is current_obs.",
            "current_obs": context["current_obs"],
            "current_node": _small_node(context["current_node"]),
            "last_5_sequence": current_game_sequence(current_memory.events, game)[-5:],
            "untried_actions": context["untried_actions"],
        }


def render_rag_graph_png(graph: dict[str, Any], *, current_obs: Any, output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import networkx as nx

    output_path.parent.mkdir(parents=True, exist_ok=True)
    draw_graph = nx.MultiDiGraph()
    for node in graph.get("nodes", {}).values():
        draw_graph.add_node(str(node["obs"]))
    for edge in graph.get("edges", {}).values():
        draw_graph.add_edge(
            str(edge["from_obs"]),
            str(edge["to_obs"]),
            act=edge["act"],
            count=edge["count"],
            terminal=edge["terminal_zero"],
        )

    positions = {str(index): (index % 4, 3 - (index // 4)) for index in range(16)}
    plt.figure(figsize=(8, 6))
    axis = plt.gca()
    node_colors = []
    for node in draw_graph.nodes():
        if str(node) == str(current_obs):
            node_colors.append("#ffd166")
        elif node == "15":
            node_colors.append("#52b788")
        elif node in {"5", "7", "11", "12"}:
            node_colors.append("#ef767a")
        else:
            node_colors.append("#8ecae6")

    nx.draw_networkx_nodes(draw_graph, positions, node_size=850, node_color=node_colors, edgecolors="#333333", ax=axis)
    nx.draw_networkx_labels(draw_graph, positions, font_size=11, font_weight="bold", ax=axis)

    pair_counts: dict[tuple[str, str], int] = {}
    for from_node, to_node, _key, data in draw_graph.edges(keys=True, data=True):
        pair = (from_node, to_node)
        index = pair_counts.get(pair, 0)
        pair_counts[pair] = index + 1
        curve = 0.42 if from_node == to_node else 0.16 + index * 0.12
        color = "#d62828" if data["terminal"] else "#2f4b7c"
        nx.draw_networkx_edges(
            draw_graph,
            positions,
            edgelist=[(from_node, to_node)],
            connectionstyle=f"arc3,rad={curve}",
            arrows=True,
            arrowstyle="-|>",
            arrowsize=16,
            width=max(1.0, min(4.5, data["count"] / 6)),
            edge_color=color,
            ax=axis,
        )
        x1, y1 = positions[from_node]
        x2, y2 = positions[to_node]
        label_x, label_y = (x1 + x2) / 2, (y1 + y2) / 2
        if from_node == to_node:
            label_x += 0.22
            label_y += 0.22
        label = f"a{data['act']} c{data['count']}"
        if data["terminal"]:
            label += " hole"
        axis.text(
            label_x,
            label_y,
            label,
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.2},
        )

    axis.set_xlim(-0.6, 3.6)
    axis.set_ylim(-0.6, 3.6)
    axis.set_aspect("equal")
    axis.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def current_game_sequence(events: list[dict[str, Any]], game: int) -> list[dict[str, Any]]:
    sequence = []
    obs = 0
    for event in events:
        if int(event.get("n_game", 0)) != int(game):
            continue
        if "error" in event:
            continue
        if "act" not in event or "obs" not in event:
            continue
        if int(event.get("n_step", 0)) == 0:
            obs = 0
        next_obs = event["obs"]
        sequence.append(
            {
                "obs": obs,
                "act": int(event["act"]),
                "next_obs": next_obs,
                "rew": float(event.get("rew", 0.0)),
            }
        )
        obs = next_obs
        if event.get("done"):
            obs = 0
    return sequence


def _small_node(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "obs": node.get("obs"),
        "seen_count": node.get("seen_count", 0),
        "actions_tried": node.get("actions_tried", []),
        "actions_untried": node.get("actions_untried", [0, 1, 2, 3]),
        "terminal_seen": node.get("terminal_seen", False),
    }
