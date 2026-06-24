"""
scorer.py

Score a candidate graph as an action policy.

Uses the same executor as the main agent — no special logic.
Three rewards, same as instruction.md:

  path_reward      can BFS find shortest paths between 10 random obs pairs?
                   reward = sum of 1/path_length for each solvable pair
  obs_reward       how many distinct obs labels are discovered?
                   reward = count / 16 (fraction of grid explored)
  compress_reward  how much smaller is the candidate vs original memory?
                   reward = 1 - compression_ratio (higher = more compressed)

total_score = path_reward + obs_reward + compress_reward
"""
from __future__ import annotations

import copy
import random
from collections import deque
from typing import Any

import networkx as nx

from .executor import execute_step, initial_env_state
from .compression import compression_ratio
from .graph_types import OBS, ACT, N, ACT_OBS, NEXT_ACTION


# ── path finding in memory ────────────────────────────────────────────────────

def _bfs_path_length(
    memory_graph: nx.MultiDiGraph,
    src_label: str,
    tgt_label: str,
) -> int | None:
    """BFS hop-count between any src obs node and any tgt obs node."""
    starts = [
        n for n, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and str(d.get("label")) == src_label
    ]
    if not starts:
        return None

    for start in starts:
        seen = {start}
        q: deque[tuple[str, int]] = deque([(start, 0)])
        while q:
            node, depth = q.popleft()
            d = memory_graph.nodes[node]
            if node != start and d.get("type") == OBS and str(d.get("label")) == tgt_label:
                return depth
            for _, tgt, edata in memory_graph.out_edges(node, data=True):
                if edata.get("type") == N and tgt not in seen:
                    seen.add(tgt)
                    q.append((tgt, depth + 1))
    return None


def path_reward(
    memory_graph: nx.MultiDiGraph,
    obs_pairs: list[tuple[str, str]],
) -> float:
    """Sum of 1/length for solvable pairs. Range [0, len(pairs)]."""
    total = 0.0
    for src, tgt in obs_pairs:
        length = _bfs_path_length(memory_graph, src, tgt)
        if length and length > 0:
            total += 1.0 / length
    return total


def obs_reward(memory_graph: nx.MultiDiGraph) -> float:
    """Fraction of 16 grid states discovered. Range [0, 1]."""
    labels = {
        str(d.get("label"))
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and not d.get("is_pattern")
    }
    return len(labels) / 16.0


def sample_obs_pairs(
    memory_graph: nx.MultiDiGraph,
    rng: random.Random,
    n: int = 10,
) -> list[tuple[str, str]]:
    """Sample n random (src, tgt) pairs from discovered obs labels."""
    labels = list({
        str(d.get("label"))
        for _, d in memory_graph.nodes(data=True)
        if d.get("type") == OBS and not d.get("is_pattern")
    })
    if len(labels) < 2:
        return []
    pairs = []
    for _ in range(n):
        a, b = rng.sample(labels, 2)
        pairs.append((a, b))
    return pairs


# ── run candidate as action graph ─────────────────────────────────────────────

def score_as_policy(
    candidate: nx.MultiDiGraph,
    env_graph: nx.MultiDiGraph,
    original_memory: nx.MultiDiGraph,
    rng: random.Random,
    n_steps: int = 300,
    obs_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Run `candidate` as action graph for n_steps using execute_step.
    Measure rewards 1, 2, 3.

    Returns a score dict including breakdown and total.
    """
    # Deep copy so scoring doesn't mutate the candidate
    action_graph = copy.deepcopy(candidate)

    # If the candidate has no act nodes at all, add defaults so executor works
    has_act = any(d.get("type") == ACT for _, d in action_graph.nodes(data=True))
    if not has_act:
        for label in ("0", "1", "2", "3"):
            action_graph.add_node(f"a:{label}", type=ACT, label=label, is_pointer=(label == "0"))
        for a in ("0", "1", "2", "3"):
            for b in ("0", "1", "2", "3"):
                action_graph.add_edge(f"a:{a}", f"a:{b}", type=N, role=NEXT_ACTION, weight=rng.random())

    # Set a pointer if none exists
    has_pointer = any(d.get("is_pointer") for _, d in action_graph.nodes(data=True))
    if not has_pointer:
        act_nodes = [n for n, d in action_graph.nodes(data=True) if d.get("type") == ACT]
        if act_nodes:
            action_graph.nodes[act_nodes[0]]["is_pointer"] = True

    memory = nx.MultiDiGraph()
    env_state = initial_env_state()
    counter = [0]
    seen_obs: set[str] = set()
    total_env_reward = 0.0

    for _ in range(n_steps):
        memory, env_state, rew = execute_step(
            action_graph, memory, env_graph, env_state, rng, counter, seen_obs
        )
        total_env_reward += rew

    # Reward 1: path finding
    if obs_pairs is None:
        obs_pairs = sample_obs_pairs(memory, rng, n=10)
    r_path = path_reward(memory, obs_pairs)

    # Reward 2: observation discovery
    r_obs = obs_reward(memory)

    # Reward 3: compression (smaller candidate vs original memory)
    r_compress = max(0.0, 1.0 - compression_ratio(candidate, original_memory))

    total = r_path + r_obs + r_compress

    return {
        "path_reward":     round(r_path, 4),
        "obs_reward":      round(r_obs, 4),
        "compress_reward": round(r_compress, 4),
        "env_reward":      round(total_env_reward, 2),
        "total_score":     round(total, 4),
        "obs_discovered":  round(r_obs * 16),
        "candidate_nodes": len(candidate.nodes),
        "memory_nodes":    len(memory.nodes),
        "obs_pairs_used":  len(obs_pairs),
    }
