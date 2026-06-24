"""
executor.py

The execution function: (action_graph, memory_graph, env_graph) → (memory_graph, reward)

All behaviour is determined by reading graph edges. No action-label
logic, no grid math, no special cases outside the graph.

Agent state is held in env_state dict:
  current_obs_node  str   e.g. "obs:3"
  done              bool  if True, next step resets to obs:0
  game              int   episode counter
  last_obs_id       str   memory node id of the most recent obs
  step              int   global step counter
"""
from __future__ import annotations

import random
from typing import Any

import networkx as nx

from .graph_types import (
    ACT, OBS, REW, DONE, N, T,
    act_node, obs_node, rew_node, done_node,
    NEXT_ACTION, ACT_OBS, OBS_REW, REW_DONE,
)
from .env_as_graph import env_step_via_graph, initial_obs_node


# ── action selection from action graph ───────────────────────────────────────

def get_pointer(action_graph: nx.MultiDiGraph) -> str | None:
    """Return the node marked is_pointer=True, or the first node."""
    for node, data in action_graph.nodes(data=True):
        if data.get("is_pointer"):
            return node
    nodes = [n for n in action_graph.nodes]
    return nodes[0] if nodes else None


def _weighted_choice(options: list[tuple[str, float]], rng: random.Random) -> str:
    total = sum(w for _, w in options)
    if total <= 0:
        return options[0][0]
    pick = rng.random() * total
    acc = 0.0
    for node, w in options:
        acc += w
        if pick <= acc:
            return node
    return options[-1][0]


def _walk_to_act(
    action_graph: nx.MultiDiGraph,
    start: str,
    rng: random.Random,
    max_hops: int,
) -> str | None:
    """
    Walk weighted N-edges from start until an act-type node is reached.
    En, Ea, and other non-act nodes are transparent.
    Returns the act node id, or None if no act is reachable.
    """
    visited: set[str] = set()
    current = start

    for _ in range(max_hops):
        data = action_graph.nodes.get(current, {})
        if data.get("type") == ACT:
            return current
        if current in visited:
            break
        visited.add(current)
        out = [
            (t, float(d.get("weight", 1.0)))
            for _, t, d in action_graph.out_edges(current, data=True)
            if d.get("type") == N and t not in visited
        ]
        if not out:
            break
        current = _weighted_choice(out, rng)

    # No act reachable on this walk → fall back to first act in graph
    for node, data in action_graph.nodes(data=True):
        if data.get("type") == ACT:
            return node
    return None


def select_action(
    action_graph: nx.MultiDiGraph,
    pointer: str,
    rng: random.Random,
    max_hops: int = 20,
) -> tuple[str, str]:
    """
    Choose the next action AND advance the pointer.

    Two-step contract:
      1. Find the act node at (or reachable from) the current pointer.
         Its label is the action to take.
      2. From that act node, walk ONE weighted N-edge to the next pointer
         position. Continue walking transparently through En/Ea nodes until
         another act node is reached. That becomes the new pointer.

    Without step 2 the pointer would never move past the first act node
    encountered, and the agent would repeat the same action forever.
    """
    # Step 1: locate the current act node → action label
    current_act = _walk_to_act(action_graph, pointer, rng, max_hops)
    if current_act is None:
        return pointer, "0"
    action_label = str(action_graph.nodes[current_act].get("label", "0"))

    # Step 2: take one weighted N-step from current_act → choose next pointer
    out = [
        (t, float(d.get("weight", 1.0)))
        for _, t, d in action_graph.out_edges(current_act, data=True)
        if d.get("type") == N
    ]
    if not out:
        # No outgoing edges → pointer stays (graceful, agent repeats action)
        return current_act, action_label

    first_hop = _weighted_choice(out, rng)
    # If the first hop landed on a non-act (En/Ea), continue walking
    next_pointer = _walk_to_act(action_graph, first_hop, rng, max_hops) or first_hop
    return next_pointer, action_label


def advance_pointer(action_graph: nx.MultiDiGraph, new_pointer: str) -> None:
    """Mark the new pointer node, clear the old one."""
    for node in action_graph.nodes:
        action_graph.nodes[node]["is_pointer"] = (node == new_pointer)


# ── memory graph writing ───────────────────────────────────────────────────────

def _next_id(prefix: str, counter: list[int]) -> str:
    nid = f"{prefix}:{counter[0]}"
    counter[0] += 1
    return nid


def write_to_memory(
    memory_graph: nx.MultiDiGraph,
    action_label: str,
    next_obs_node: str,
    env_graph: nx.MultiDiGraph,
    env_state: dict[str, Any],
    counter: list[int],
    first_visit: bool = False,
) -> tuple[str, str, str, str]:
    """
    Add act/obs/rew/done nodes + edges to memory_graph.
    Returns (act_id, obs_id, rew_id, done_id).
    """
    step = env_state["step"]
    game = env_state["game"]

    act_id  = _next_id("act",  counter)
    obs_id  = _next_id("obs",  counter)
    rew_id  = _next_id("rew",  counter)
    done_id = _next_id("done", counter)

    obs_label = env_graph.nodes[next_obs_node].get("label", "?")
    reward    = env_graph.nodes[next_obs_node].get("reward", 0.0)
    terminal  = env_graph.nodes[next_obs_node].get("terminal", False)

    memory_graph.add_node(act_id,  **act_node(action_label, step=step, game=game))
    memory_graph.add_node(obs_id,  **obs_node(obs_label,    step=step, game=game,
                                               env_obs=next_obs_node,
                                               is_first_visit=first_visit))
    memory_graph.add_node(rew_id,  **rew_node(reward,       step=step, game=game))
    memory_graph.add_node(done_id, **done_node(terminal,    step=step, game=game))

    # Connect previous obs → action
    prev_obs = env_state.get("last_obs_id")
    if prev_obs and prev_obs in memory_graph:
        memory_graph.add_edge(prev_obs, act_id, type=N, role=NEXT_ACTION)

    memory_graph.add_edge(act_id,  obs_id,  type=N, role=ACT_OBS)
    memory_graph.add_edge(obs_id,  rew_id,  type=N, role=OBS_REW)
    memory_graph.add_edge(rew_id,  done_id, type=N, role=REW_DONE)

    return act_id, obs_id, rew_id, done_id


# ── main execute function ─────────────────────────────────────────────────────

def execute_step(
    action_graph: nx.MultiDiGraph,
    memory_graph: nx.MultiDiGraph,
    env_graph: nx.MultiDiGraph,
    env_state: dict[str, Any],
    rng: random.Random,
    counter: list[int],
    seen_obs: set[str],
) -> tuple[nx.MultiDiGraph, dict[str, Any], float]:
    """
    One environment step.

    Reads action from action_graph (graph walk).
    Reads transition from env_graph (edge lookup).
    Writes to memory_graph (node + edge creation).

    Returns (updated_memory, new_env_state, reward).
    """
    current = env_state.get("current_obs", initial_obs_node())
    if env_state.get("done", False):
        current = initial_obs_node()
        env_state = {**env_state, "done": False, "game": env_state.get("game", 1) + 1}

    # 1. Select action from action graph
    pointer = get_pointer(action_graph)
    if pointer is None:
        pointer = next(iter(action_graph.nodes), None)
    new_pointer, action = select_action(action_graph, pointer, rng)
    advance_pointer(action_graph, new_pointer)

    # 2. Apply env transition (pure graph read)
    next_obs_node, reward, terminal = env_step_via_graph(env_graph, current, action)

    # 3. Track first visit (graph attribute, not external logic)
    obs_label = env_graph.nodes[next_obs_node].get("label", "?")
    first_visit = obs_label not in seen_obs
    seen_obs.add(obs_label)

    # 4. Write to memory graph
    act_id, obs_id, rew_id, done_id = write_to_memory(
        memory_graph, action, next_obs_node, env_graph, env_state, counter, first_visit
    )

    new_state = {
        "current_obs": next_obs_node,
        "done": terminal,
        "last_obs_id": obs_id,
        "step": env_state.get("step", 0) + 1,
        "game": env_state.get("game", 1),
    }

    return memory_graph, new_state, reward


def build_initial_action_graph(seed: int = 0) -> nx.MultiDiGraph:
    """
    Simplest action graph: 4 act nodes, fully connected N-edges, random weights.
    Pointer starts at a:0.
    """
    rng = random.Random(seed)
    g = nx.MultiDiGraph()
    for label in ("0", "1", "2", "3"):
        g.add_node(f"a:{label}", **act_node(label, is_pointer=(label == "0")))
    for src_l in ("0", "1", "2", "3"):
        for tgt_l in ("0", "1", "2", "3"):
            g.add_edge(f"a:{src_l}", f"a:{tgt_l}",
                       type=N, role="next_action",
                       weight=rng.random() + 0.1)
    return g


def initial_env_state() -> dict[str, Any]:
    return {
        "current_obs": initial_obs_node(),
        "done": False,
        "last_obs_id": None,
        "step": 0,
        "game": 1,
    }
