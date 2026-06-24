"""
agent.py

Agent that acts, records memory, discovers patterns, and refines policy.

Key design
----------
PolicyGraph   action graph with obs-conditional T-link specializations.
              Transformation rule: never remove. Add T-link from current
              action node to a specialized version (add obs/$X context).
AgentMemory   nx.MultiDiGraph in the same schema as joined_memory / batch.
ShadowPointer all memory nodes with the same (type, label) as current node.

Rewards
-------
env_reward    from the environment (reach obs:15)
first_visit   0.5 the first time a new obs label is seen
path_reward   > 0 when shortest path between a random obs pair shrinks
compression   proportional to new zero-entropy objects found in own memory
memory_fine   -0.01 per memory node over the 300-node limit
"""
from __future__ import annotations

import json
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_DIR / "run"
for _p in (str(PROJECT_DIR), str(RUN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from joined_memory import MEMORY_TYPES          # noqa: E402
from object_generator import generate_objects, ObjectCandidate  # noqa: E402

# ── constants ──────────────────────────────────────────────────────────────────
MEMORY_LIMIT = 300
FINE_PER_EXCESS = 0.01
FIRST_VISIT_REWARD = 0.5
PATH_REWARD_SCALE = 1.0
COMPRESSION_SCALE = 0.1
EDIT_EVERY = 10
MIN_SUPPORT = 3


# ── grid world ─────────────────────────────────────────────────────────────────

def grid_step(obs: int, action: int) -> tuple[int, float, bool]:
    """4×4 FrozenLake-style grid. 0=L 1=D 2=R 3=U. Holes: {5,7,11,12}. Goal: 15."""
    row, col = divmod(obs, 4)
    if action == 0:   col = max(0, col - 1)
    elif action == 1: row = min(3, row + 1)
    elif action == 2: col = min(3, col + 1)
    elif action == 3: row = max(0, row - 1)
    next_obs = row * 4 + col
    done = next_obs in {5, 7, 11, 12, 15}
    return next_obs, (1.0 if next_obs == 15 else 0.0), done


# ── memory ─────────────────────────────────────────────────────────────────────

class AgentMemory:
    """
    Own nx.MultiDiGraph in the joined_memory schema.

    Chain: obs -N(next_action)-> act -N(act_obs)-> obs -N(obs_rew)-> rew -N(rew_done)-> done
    Inter-episode edges carry inter_run=True / reset_obs="0" so object_generator skips them.
    """

    def __init__(self) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._counter = 0
        self.last_action_id: str | None = None
        self.last_obs_id: str | None = None
        self.current_obs: int = 0
        self.previous_done: bool = False
        self.step: int = 0
        self.game: int = 1

    def record_action(self, action: int) -> str:
        nid = self._nid("act")
        self.graph.add_node(nid, label=str(action), type="act", step=self.step, game=self.game)
        if self.last_obs_id is not None:
            edge: dict[str, Any] = {"type": "N", "role": "next_action"}
            if self.previous_done:
                edge["inter_run"] = True
                edge["reset_obs"] = "0"
            self.graph.add_edge(self.last_obs_id, nid, **edge)
        self.last_action_id = nid
        return nid

    def record_event(self, obs: int, rew: float, done: bool, *, first_visit: bool = False) -> tuple[str, str, str]:
        oid, rid, did = self._nid("obs"), self._nid("rew"), self._nid("done")
        g = self.game
        s = self.step
        self.graph.add_node(oid, label=str(obs),   type="obs",  step=s, game=g, is_first_visit=first_visit)
        self.graph.add_node(rid, label=str(rew),   type="rew",  step=s, game=g)
        self.graph.add_node(did, label=str(done),  type="done", step=s, game=g)
        assert self.last_action_id is not None
        self.graph.add_edge(self.last_action_id, oid, type="N", role="act_obs")
        self.graph.add_edge(oid, rid, type="N", role="obs_rew")
        self.graph.add_edge(rid, did, type="N", role="rew_done")
        self.current_obs = obs
        self.previous_done = done
        self.last_obs_id = oid
        if done:
            self.game += 1
        self.step += 1
        return oid, rid, did

    # ── query helpers ──────────────────────────────────────────────────────────

    def shadow_nodes(self, label: str, node_type: str) -> list[str]:
        """All concrete memory nodes with matching type+label (shadow pointers)."""
        return [
            n for n, d in self.graph.nodes(data=True)
            if d.get("type") == node_type
            and str(d.get("label")) == label
            and not d.get("is_pattern")
        ]

    def successors_role(self, node: str, role: str) -> list[str]:
        return [
            t for _, t, d in self.graph.out_edges(node, data=True)
            if d.get("type") == "N" and d.get("role") == role
        ]

    def obs_labels(self) -> list[str]:
        return list({
            str(d.get("label"))
            for _, d in self.graph.nodes(data=True)
            if d.get("type") == "obs" and not d.get("is_pattern")
        })

    def shortest_obs_path(self, src_label: str, tgt_label: str) -> int | None:
        """BFS hop-count (in memory edges) from first src-obs to any tgt-obs."""
        for start in self.shadow_nodes(src_label, "obs"):
            result = self._bfs(start, tgt_label)
            if result is not None:
                return result
        return None

    def _bfs(self, start: str, tgt_label: str) -> int | None:
        seen = {start}
        q: deque[tuple[str, int]] = deque([(start, 0)])
        while q:
            node, depth = q.popleft()
            d = self.graph.nodes[node]
            if node != start and d.get("type") == "obs" and str(d.get("label")) == tgt_label:
                return depth
            for _, tgt, ed in self.graph.out_edges(node, data=True):
                if ed.get("type") == "N" and tgt not in seen:
                    seen.add(tgt)
                    q.append((tgt, depth + 1))
        return None

    @property
    def node_count(self) -> int:
        return len(self.graph.nodes)

    def _nid(self, prefix: str) -> str:
        nid = f"{prefix}:{self._counter}"
        self._counter += 1
        return nid


# ── shadow pointer reading ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class ShadowReading:
    obs_label: str
    occurrences: int
    next_action_counts: dict[str, int]   # action_label -> count seen
    next_obs_by_action: dict[str, dict[str, int]]  # action -> {next_obs -> count}
    avg_reward_by_action: dict[str, float]          # action -> avg immediate reward


def read_shadow(memory: AgentMemory, obs_label: str) -> ShadowReading:
    nodes = memory.shadow_nodes(obs_label, "obs")
    act_counts: dict[str, int] = {}
    next_obs: dict[str, dict[str, int]] = {}
    rew_sums: dict[str, float] = {}
    rew_counts: dict[str, int] = {}

    for obs_node in nodes:
        for act_node in memory.successors_role(obs_node, "next_action"):
            al = str(memory.graph.nodes[act_node].get("label"))
            act_counts[al] = act_counts.get(al, 0) + 1
            for nxt in memory.successors_role(act_node, "act_obs"):
                nl = str(memory.graph.nodes[nxt].get("label"))
                next_obs.setdefault(al, {})[nl] = next_obs.get(al, {}).get(nl, 0) + 1
                for rew_node in memory.successors_role(nxt, "obs_rew"):
                    rv = float(memory.graph.nodes[rew_node].get("label", 0))
                    rew_sums[al] = rew_sums.get(al, 0.0) + rv
                    rew_counts[al] = rew_counts.get(al, 0) + 1

    avg_rew = {
        a: rew_sums[a] / rew_counts[a]
        for a in rew_sums
        if rew_counts.get(a, 0) > 0
    }
    return ShadowReading(
        obs_label=obs_label,
        occurrences=len(nodes),
        next_action_counts=act_counts,
        next_obs_by_action=next_obs,
        avg_reward_by_action=avg_rew,
    )


def best_action_by_reward(shadow: ShadowReading) -> str | None:
    """Action with highest average immediate reward from shadow history."""
    if not shadow.avg_reward_by_action:
        return max(shadow.next_action_counts, key=shadow.next_action_counts.get) if shadow.next_action_counts else None
    return max(shadow.avg_reward_by_action, key=shadow.avg_reward_by_action.get)


# ── policy graph ───────────────────────────────────────────────────────────────

class PolicyGraph:
    """
    Action graph with obs-conditional T-link specializations.

    Nodes: {id, label, type="act_option", [obs_condition], [parent]}
    Edges:
      type="N"  weighted next-action (normal walk)
      type="T"  specialization link with obs_condition (add obs/$X context)

    Transformation rule (from transformation.py):
      Nothing removed. Add T-link: parent -T(obs=X)-> parent:obs:X
      The specialized node inherits N-links with optional weight boost.
    """

    def __init__(self, actions: list[int] | None = None, seed: int = 0) -> None:
        actions = [0, 1, 2, 3] if actions is None else list(actions)
        self.rng = random.Random(seed)
        self.nodes: list[dict[str, Any]] = [
            {"id": f"a:{a}", "label": str(a), "type": "act_option"} for a in actions
        ]
        self.edges: list[dict[str, Any]] = []
        for src in self.nodes:
            for tgt in self.nodes:
                self.edges.append({
                    "from": src["id"], "to": tgt["id"],
                    "type": "N", "weight": self.rng.random() + 0.1,
                })
        self.pointer: str = self.nodes[0]["id"]

    # ── action selection ───────────────────────────────────────────────────────

    def select_action(self, obs_label: str) -> int:
        """
        1. Resolve T-links from current pointer (exact obs match beats $X wildcard).
        2. Weighted N-edge walk from effective node.
        3. Advance pointer to chosen node.
        """
        effective = self._resolve_t(self.pointer, obs_label)
        chosen = self._weighted_next(effective)
        self.pointer = chosen
        return int(next(n["label"] for n in self.nodes if n["id"] == chosen))

    def _resolve_t(self, node_id: str, obs_label: str) -> str:
        for cond in (obs_label, "$X"):
            for e in self.edges:
                if e["from"] == node_id and e.get("type") == "T" and e.get("obs_condition") == cond:
                    return e["to"]
        return node_id

    def _weighted_next(self, node_id: str) -> str:
        out = [e for e in self.edges if e["from"] == node_id and e.get("type") == "N" and float(e.get("weight", 0)) > 0]
        if not out:
            return self.nodes[0]["id"]
        total = sum(float(e["weight"]) for e in out)
        pick = self.rng.random() * total
        acc = 0.0
        for e in out:
            acc += float(e["weight"])
            if pick <= acc:
                return e["to"]
        return out[-1]["to"]

    # ── transformation: add T-link specialization ──────────────────────────────

    def add_obs_branch(
        self,
        parent_id: str,
        obs_condition: str,
        preferred_action: str | None = None,
        boost: float = 5.0,
    ) -> str:
        """
        T-link transformation (from transformation.py pattern):
          parent -T(obs=obs_condition)-> parent:obs:obs_condition

        Creates a specialized action node for when the agent observes
        obs_condition after being at parent_id. Nothing is removed.
        Inherits parent's N-links, optionally boosting preferred_action.
        Returns the new (or existing) specialized node id.
        """
        new_id = f"{parent_id}:obs:{obs_condition}"
        if any(n["id"] == new_id for n in self.nodes):
            if preferred_action is not None:
                self._boost(new_id, preferred_action, boost)
            return new_id

        parent = next((n for n in self.nodes if n["id"] == parent_id), None)
        if parent is None:
            return parent_id

        self.nodes.append({**parent, "id": new_id, "parent": parent_id, "obs_condition": obs_condition})
        self.edges.append({"from": parent_id, "to": new_id, "type": "T", "obs_condition": obs_condition})

        for e in list(self.edges):
            if e["from"] == parent_id and e.get("type") == "N":
                w = float(e.get("weight", 1.0))
                tgt_node = next((n for n in self.nodes if n["id"] == e["to"]), None)
                if preferred_action is not None and tgt_node and str(tgt_node.get("label")) == preferred_action:
                    w *= boost
                self.edges.append({**e, "from": new_id, "weight": w})

        return new_id

    def add_wildcard_branch(self, parent_id: str, preferred_action: str | None = None, boost: float = 3.0) -> str:
        """T-link with $X wildcard: lower priority than exact obs match."""
        return self.add_obs_branch(parent_id, "$X", preferred_action, boost)

    def _boost(self, node_id: str, action_label: str, factor: float) -> None:
        for e in self.edges:
            if e["from"] == node_id and e.get("type") == "N":
                tgt = next((n for n in self.nodes if n["id"] == e["to"]), None)
                if tgt and str(tgt.get("label")) == action_label:
                    e["weight"] = float(e.get("weight", 1.0)) * factor

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "pointer": self.pointer}


# ── reward tracker ─────────────────────────────────────────────────────────────

@dataclass
class RewardTracker:
    seen_obs: set[str] = field(default_factory=set)
    best_paths: dict[tuple[str, str], int] = field(default_factory=dict)
    prev_compression: float = 0.0
    total_env: float = 0.0
    total_intrinsic: float = 0.0

    def first_visit(self, obs_label: str) -> float:
        if obs_label not in self.seen_obs:
            self.seen_obs.add(obs_label)
            return FIRST_VISIT_REWARD
        return 0.0

    def path_reward(self, memory: AgentMemory, rng: random.Random) -> float:
        labels = memory.obs_labels()
        if len(labels) < 2:
            return 0.0
        src, tgt = rng.sample(labels, 2)
        length = memory.shortest_obs_path(src, tgt)
        if length is None:
            return 0.0
        key = (src, tgt)
        prev = self.best_paths.get(key, length + 1)
        if length < prev:
            self.best_paths[key] = length
            return PATH_REWARD_SCALE / max(length, 1)
        return 0.0

    def compression_reward(self, candidates: list[ObjectCandidate]) -> float:
        score = sum(c.score for c in candidates if c.env_h < 1e-6 and c.support >= MIN_SUPPORT)
        gain = max(0.0, score - self.prev_compression) * COMPRESSION_SCALE
        self.prev_compression = max(self.prev_compression, score)
        return gain

    def memory_fine(self, memory: AgentMemory) -> float:
        return -max(0, memory.node_count - MEMORY_LIMIT) * FINE_PER_EXCESS


# ── agent ──────────────────────────────────────────────────────────────────────

class Agent:
    """
    One agent step:
    1. Read shadow pointers at effective current obs.
    2. Select action via policy (T-link resolution + weighted walk).
    3. Step grid env.
    4. Record action + event in memory (inter-episode edges marked inter_run=True).
    5. Compute rewards.
    6. Every EDIT_EVERY steps: run object_generator → edit policy.
    """

    def __init__(self, seed: int = 0) -> None:
        self.memory = AgentMemory()
        self.policy = PolicyGraph(seed=seed)
        self.tracker = RewardTracker()
        self.rng = random.Random(seed)
        self.step_count = 0
        self._last_candidates: list[ObjectCandidate] = []

    # ── step ──────────────────────────────────────────────────────────────────

    def step(self) -> tuple[float, dict[str, Any]]:
        # effective obs: reset to 0 after done
        effective_obs = 0 if self.memory.previous_done else self.memory.current_obs
        obs_label = str(effective_obs)

        # shadow pointers: history of this state
        shadow = read_shadow(self.memory, obs_label)

        # choose action (obs-conditional T-link policy)
        action = self.policy.select_action(obs_label)

        # env
        next_obs, env_rew, done = grid_step(effective_obs, action)

        # record — flag first_visit BEFORE updating seen_obs
        is_first = str(next_obs) not in self.tracker.seen_obs
        self.memory.record_action(action)
        self.memory.record_event(next_obs, env_rew, done, first_visit=is_first)

        # rewards
        r_env   = env_rew
        r_first = self.tracker.first_visit(str(next_obs))
        # hole penalty: terminal with no env reward = bad (agent learns to avoid)
        r_hole  = -0.5 if (done and env_rew == 0.0) else 0.0
        r_path  = self.tracker.path_reward(self.memory, self.rng) if self.step_count % 5 == 0 else 0.0
        r_comp  = 0.0
        r_fine  = self.tracker.memory_fine(self.memory)

        # Emergency hard cap: remove oldest events if way over limit
        if self.memory.node_count > MEMORY_LIMIT * 2:
            self._emergency_trim(target=MEMORY_LIMIT)

        if self.step_count % EDIT_EVERY == 0 and self.memory.node_count >= 12:
            r_comp = self._edit_policy()

        total = r_env + r_first + r_hole + r_path + r_comp + r_fine
        self.tracker.total_env += r_env
        self.tracker.total_intrinsic += r_first + r_hole + r_path + r_comp + r_fine
        self.step_count += 1

        return total, {
            "step": self.step_count,
            "obs": obs_label,
            "action": action,
            "next_obs": str(next_obs),
            "done": done,
            "r_env": r_env, "r_first": r_first, "r_hole": r_hole,
            "r_path": r_path, "r_comp": r_comp, "r_fine": r_fine,
            "total": total,
            "shadow_occurrences": shadow.occurrences,
            "memory_nodes": self.memory.node_count,
            "policy_nodes": len(self.policy.nodes),
        }

    # ── emergency memory trim ──────────────────────────────────────────────────

    def _emergency_trim(self, target: int = MEMORY_LIMIT) -> None:
        """Remove oldest act+event quads until memory is at or below target."""
        g = self.memory.graph
        active = {n for n in [self.memory.last_action_id, self.memory.last_obs_id] if n}
        # collect all act nodes sorted by their counter (oldest first)
        act_nodes = sorted(
            [n for n, d in g.nodes(data=True) if d.get("type") == "act" and not d.get("is_pattern")],
            key=lambda n: int(n.split(":")[-1]) if n.split(":")[-1].isdigit() else 0,
        )
        for act in act_nodes:
            if g.number_of_nodes() <= target:
                break
            if act in active:
                continue
            obs_dsts = self.memory.successors_role(act, "act_obs")
            if any(g.nodes.get(o, {}).get("is_first_visit") for o in obs_dsts):
                continue
            to_rm = {act}
            for obs in obs_dsts:
                to_rm.add(obs)
                for rew in self.memory.successors_role(obs, "obs_rew"):
                    to_rm.add(rew)
                    for done in self.memory.successors_role(rew, "rew_done"):
                        to_rm.add(done)
            g.remove_nodes_from(to_rm)

    # ── policy editing ─────────────────────────────────────────────────────────

    # ── memory pruning (heap) ──────────────────────────────────────────────────

    def prune_memory(self, candidates: list[ObjectCandidate], keep: int = 4) -> int:
        """
        Heap-style memory compression: for each zero-entropy pattern with many
        matches, keep only `keep` Ea instances and remove the surplus concrete
        nodes (act, obs, rew, done quads) from the graph.

        Only the last after-transformation Ep/Ea layer counts. Redundant
        repetitions of already-known patterns are pruned.

        Returns number of nodes removed.
        """
        removed = 0
        g = self.memory.graph
        for cand in candidates:
            if cand.env_h > 1e-6 or cand.support <= keep or self.memory.node_count <= MEMORY_LIMIT:
                continue
            # sort matches oldest-first, keep only last `keep`
            def _match_step(m: dict) -> int:
                steps = [int(g.nodes[n].get("step", 0)) for n in m.values() if n in g]
                return min(steps) if steps else 0

            sorted_matches = sorted(cand.matches, key=_match_step)
            to_prune = sorted_matches[:-keep]  # drop oldest, keep newest
            active = {n for n in [self.memory.last_action_id, self.memory.last_obs_id] if n}
            removable: set[str] = set()
            for match in to_prune:
                act_mem = match.get(cand.pattern.action_pid)
                if act_mem is None or act_mem not in g or act_mem in active:
                    continue
                obs_dsts = self.memory.successors_role(act_mem, "act_obs")
                # Skip events that contain first-visit evidence — keep the full chain
                if any(g.nodes.get(o, {}).get("is_first_visit") for o in obs_dsts):
                    continue
                removable.add(act_mem)
                for obs in obs_dsts:
                    removable.add(obs)
                    for rew in self.memory.successors_role(obs, "obs_rew"):
                        removable.add(rew)
                        for done in self.memory.successors_role(rew, "rew_done"):
                            removable.add(done)
            g.remove_nodes_from(removable)
            removed += len(removable)
        return removed

    def _edit_policy(self) -> float:
        """
        Run object_generator on own memory graph.

        For each zero-entropy obs+act pattern:
        - Shadow-read the action node's observed context
        - Estimate best next action from shadow history
        - Add T-link specialization: act_node -T(obs=X)-> act_node:obs:X
          with boosted weight toward the estimated best next action

        Also adds $X wildcard branches for action-only zero-entropy patterns
        (these arise when all obs lead deterministically through that action).

        Returns the compression reward gain.
        """
        if self.memory.node_count < 8:
            return 0.0

        _, candidates = generate_objects(self.memory.graph, min_support=MIN_SUPPORT, max_depth=3)
        self._last_candidates = candidates
        comp_reward = self.tracker.compression_reward(candidates)

        for cand in candidates:
            if cand.env_h > 1e-6:
                continue

            act_pnode = cand.pattern.get_node(cand.pattern.action_pid)
            obs_pnodes = [n for n in cand.pattern.nodes if n.pid != cand.pattern.action_pid]

            # obs + act pattern (size=3): add per-obs T-link
            if obs_pnodes and cand.pattern.size == 3:
                obs_pnode = obs_pnodes[0]
                for match in cand.matches[:8]:
                    act_mem = match.get(cand.pattern.action_pid)
                    obs_mem = match.get(obs_pnode.pid)
                    if act_mem is None or obs_mem is None:
                        continue
                    if act_mem not in self.memory.graph or obs_mem not in self.memory.graph:
                        continue
                    act_label = str(self.memory.graph.nodes[act_mem].get("label"))
                    obs_label = str(self.memory.graph.nodes[obs_mem].get("label"))
                    # what is the best next action after this (obs+act) → next_obs?
                    next_obs_nodes = self.memory.successors_role(act_mem, "act_obs")
                    if not next_obs_nodes:
                        continue
                    next_obs_label = str(self.memory.graph.nodes[next_obs_nodes[0]].get("label"))
                    next_shadow = read_shadow(self.memory, next_obs_label)
                    best_next = best_action_by_reward(next_shadow)

                    act_graph_id = f"a:{act_label}"
                    if any(n["id"] == act_graph_id for n in self.policy.nodes):
                        self.policy.add_obs_branch(
                            parent_id=act_graph_id,
                            obs_condition=obs_label,
                            preferred_action=best_next,
                            boost=4.0,
                        )

            # act-only pattern: if action itself is wildcard-predictable, add $X branch
            elif not obs_pnodes and act_pnode.match_label is not None:
                act_label = act_pnode.match_label
                act_graph_id = f"a:{act_label}"
                if any(n["id"] == act_graph_id for n in self.policy.nodes):
                    self.policy.add_wildcard_branch(act_graph_id)

        # heap pruning happens after policy edit so matches are still valid above
        self.prune_memory(candidates, keep=MIN_SUPPORT + 1)

        return comp_reward

    # ── summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        seen = sorted(self.tracker.seen_obs, key=lambda x: int(x) if x.isdigit() else x)
        zero_h = [c for c in self._last_candidates if c.env_h < 1e-6]
        return {
            "steps": self.step_count,
            "memory_nodes": self.memory.node_count,
            "games_played": self.memory.game,
            "obs_discovered": len(seen),
            "obs_labels": seen,
            "total_env_reward": round(self.tracker.total_env, 3),
            "total_intrinsic_reward": round(self.tracker.total_intrinsic, 3),
            "policy_nodes": len(self.policy.nodes),
            "policy_t_links": sum(1 for e in self.policy.edges if e.get("type") == "T"),
            "best_paths_found": len(self.tracker.best_paths),
            "zero_entropy_objects": len(zero_h),
            "top_objects": [c.to_row() for c in zero_h[:5]],
        }


# ── run ────────────────────────────────────────────────────────────────────────

def run(steps: int = 300, seed: int = 0, verbose: bool = True) -> Agent:
    agent = Agent(seed=seed)
    for i in range(steps):
        reward, info = agent.step()
        if verbose and (i % 50 == 0 or info["r_env"] > 0 or info["r_first"] > 0):
            tag = ""
            if info["r_env"] > 0:   tag += " ★ENV"
            if info["r_first"] > 0: tag += " ✦NEW"
            if info["r_comp"] > 0:  tag += " ◆COMP"
            print(
                f"step={i:4d}  {info['obs']:>2}→{info['next_obs']:>2}"
                f"  act={info['action']}"
                f"  r={reward:+.3f}"
                f"  mem={info['memory_nodes']:3d}"
                f"  shad={info['shadow_occurrences']:3d}"
                f"  pol={info['policy_nodes']:3d}"
                + tag
            )
    print("\n=== Summary ===")
    print(json.dumps(agent.summary(), indent=2))
    return agent


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    seed  = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    run(steps=steps, seed=seed)
