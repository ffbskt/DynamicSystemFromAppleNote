"""
env_as_graph.py

The 4×4 FrozenLake grid encoded as a pure graph.

No imperative transition logic anywhere. The graph IS the env specification.
The executor reads this graph to step the environment.

Grid layout (obs labels):
   0  1  2  3
   4  5  6  7
   8  9 10 11
  12 13 14 15

Holes (terminal, reward=0): obs 5, 7, 11, 12
Goal  (terminal, reward=1): obs 15

Actions encoded on edge attribute `action`:
  "0" = L (col-1)
  "1" = D (row+1)
  "2" = R (col+1)
  "3" = U (row-1)

Change env by editing this graph only — no other file needs to change.
"""
from __future__ import annotations

import networkx as nx
from .graph_types import (
    obs_node, transition_edge, verify_env_graph,
    OBS, N, TRANSITION,
)

HOLES = frozenset({5, 7, 11, 12})
GOAL  = 15
GRID_SIZE = 16

# action index → (row_delta, col_delta)
_ACTION_DELTA = {
    "0": (0, -1),   # L
    "1": (1,  0),   # D
    "2": (0,  1),   # R
    "3": (-1, 0),   # U
}


def build_env_graph() -> nx.MultiDiGraph:
    """
    Return the complete env graph.
    Every (obs, action) pair has exactly one transition edge.
    """
    g = nx.MultiDiGraph()

    # Add all obs nodes
    for obs in range(GRID_SIZE):
        terminal = (obs in HOLES) or (obs == GOAL)
        reward   = 1.0 if obs == GOAL else 0.0
        g.add_node(
            f"obs:{obs}",
            **obs_node(str(obs), terminal=terminal, reward=reward),
        )

    # Add transition edges.
    # Terminal nodes still have outgoing edges (the env resets them),
    # but the executor handles reset by returning to obs:0 when terminal.
    for obs in range(GRID_SIZE):
        row, col = divmod(obs, 4)
        for action, (dr, dc) in _ACTION_DELTA.items():
            new_row = max(0, min(3, row + dr))
            new_col = max(0, min(3, col + dc))
            next_obs = new_row * 4 + new_col
            g.add_edge(
                f"obs:{obs}",
                f"obs:{next_obs}",
                **transition_edge(action),
            )

    return g


def env_step_via_graph(
    env_graph: nx.MultiDiGraph,
    current_obs_node: str,
    action: str,
) -> tuple[str, float, bool]:
    """
    Read the transition from env_graph.
    Returns (next_obs_node, reward, terminal).

    This is the ONLY place the env is "executed". It reads graph edges.
    """
    for _, target, data in env_graph.out_edges(current_obs_node, data=True):
        if data.get("role") == TRANSITION and str(data.get("action")) == str(action):
            t_data = env_graph.nodes[target]
            return target, t_data.get("reward", 0.0), t_data.get("terminal", False)
    # No matching edge → stay (should not happen if env_graph is complete)
    return current_obs_node, 0.0, False


def initial_obs_node() -> str:
    return "obs:0"


def self_check(env_graph: nx.MultiDiGraph) -> None:
    """Raise if the env graph fails semantic checks."""
    violations = verify_env_graph(env_graph)
    if violations:
        raise AssertionError("env_graph violations:\n" + "\n".join(violations))
