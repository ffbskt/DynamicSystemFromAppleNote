"""
object_generator.py

Automatic generator of predictive subgraph objects from memory.

An object is a pattern (subgraph) that:
  - appears many times in memory   (high support)
  - when known, leaves little uncertainty in env output  (low entropy)
  - is as small as possible        (good compression)

Key insight
-----------
  act alone        → H(env_out | action) ≈ 1.66  (uncertain)
  obs + act        → H(env_out | obs, action) = 0  (fully determined)

The generator discovers this automatically by specializing patterns and
scoring them with the conditional weighted entropy.

Algorithm
---------
  seed: act:$X  (universal action object)
  specialize: label-constrain wildcard nodes OR add predecessor obs
  score: H(env_out | concrete binding), support, size
  beam: keep top-K non-zero-entropy candidates per depth level
  repeat up to max_depth levels

Usage
-----
  python object_generator.py [path/to/batch_dir]
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_DIR / "run"
for _p in (str(PROJECT_DIR), str(RUN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from joined_memory import join_batch_runs, MEMORY_TYPES  # noqa: E402

DEFAULT_BATCH_DIR = RUN_DIR / "last_batch"
WILDCARD = "$X"


# ── Pattern ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PatternNode:
    """Node slot in a pattern. None = wildcard ($X)."""
    pid: str
    match_type: str | None = None
    match_label: str | None = None

    def matches(self, data: dict[str, Any]) -> bool:
        if data.get("is_pattern") or data.get("type") not in MEMORY_TYPES:
            return False
        if self.match_type is not None and data.get("type") != self.match_type:
            return False
        if self.match_label is not None and str(data.get("label")) != self.match_label:
            return False
        return True

    def desc(self) -> str:
        return f"{self.match_type or WILDCARD}:{self.match_label or WILDCARD}"


@dataclass(frozen=True)
class PatternEdge:
    """Directed edge slot in a pattern (always type N)."""
    from_pid: str
    to_pid: str
    role: str


@dataclass(frozen=True)
class Pattern:
    """Small subgraph pattern with one designated action node."""
    nodes: tuple[PatternNode, ...]
    edges: tuple[PatternEdge, ...]
    action_pid: str

    @property
    def size(self) -> int:
        return len(self.nodes) + len(self.edges)

    def get_node(self, pid: str) -> PatternNode:
        return next(n for n in self.nodes if n.pid == pid)

    def desc(self) -> str:
        """Human-readable chain description."""
        if not self.edges:
            return self.get_node(self.action_pid).desc()
        pid_to_node = {n.pid: n for n in self.nodes}
        to_pids = {e.to_pid for e in self.edges}
        heads = [n.pid for n in self.nodes if n.pid not in to_pids]
        current = heads[0] if heads else self.nodes[0].pid
        parts = [pid_to_node[current].desc()]
        for _ in range(len(self.edges)):
            for edge in self.edges:
                if edge.from_pid == current:
                    parts.append(f"-N({edge.role})->")
                    parts.append(pid_to_node[edge.to_pid].desc())
                    current = edge.to_pid
                    break
        return " ".join(parts)


# ── Matching ──────────────────────────────────────────────────────────────────

Match = dict[str, str]  # pid -> memory_node_id


def match_pattern(graph: nx.MultiDiGraph, pattern: Pattern) -> list[Match]:
    """Find all {pid -> node_id} assignments satisfying pattern in graph."""
    action_pnode = pattern.get_node(pattern.action_pid)
    results: list[Match] = []
    for node, data in graph.nodes(data=True):
        if action_pnode.matches(data):
            _extend(graph, pattern, {pattern.action_pid: node}, results)
    return results


def _extend(
    graph: nx.MultiDiGraph,
    pattern: Pattern,
    assignment: Match,
    results: list[Match],
) -> None:
    if len(assignment) == len(pattern.nodes):
        for edge in pattern.edges:
            if not _has_n_edge(graph, assignment[edge.from_pid], assignment[edge.to_pid], edge.role):
                return
        results.append(dict(assignment))
        return

    for edge in pattern.edges:
        if edge.from_pid in assignment and edge.to_pid not in assignment:
            src = assignment[edge.from_pid]
            tgt_pnode = pattern.get_node(edge.to_pid)
            for _, tgt, edata in graph.out_edges(src, data=True):
                if (
                    edata.get("type") == "N"
                    and edata.get("role") == edge.role
                    and tgt_pnode.matches(graph.nodes[tgt])
                    and tgt not in assignment.values()
                ):
                    _extend(graph, pattern, {**assignment, edge.to_pid: tgt}, results)
            return

        if edge.to_pid in assignment and edge.from_pid not in assignment:
            tgt = assignment[edge.to_pid]
            src_pnode = pattern.get_node(edge.from_pid)
            for src, _, edata in graph.in_edges(tgt, data=True):
                if (
                    edata.get("type") == "N"
                    and edata.get("role") == edge.role
                    and not edata.get("inter_run")  # skip synthetic run-boundary links
                    and src_pnode.matches(graph.nodes[src])
                    and src not in assignment.values()
                ):
                    _extend(graph, pattern, {**assignment, edge.from_pid: src}, results)
            return


def _has_n_edge(graph: nx.MultiDiGraph, src: str, tgt: str, role: str) -> bool:
    return any(
        d.get("type") == "N" and d.get("role") == role
        for d in graph.get_edge_data(src, tgt, default={}).values()
    )


# ── Entropy ───────────────────────────────────────────────────────────────────

def env_entropy(
    graph: nx.MultiDiGraph,
    pattern: Pattern,
    matches: list[Match],
    *,
    base: float = 2.0,
) -> float:
    """Weighted H(env_out | concrete pattern binding) over all matches.

    Groups matches by their concrete (type:label) binding, computes H per
    group, then returns the support-weighted average.  This is the correct
    conditional entropy: H = 0 means every concrete binding fully determines
    the env output.
    """
    context_counts: dict[str, dict[str, int]] = {}
    for match in matches:
        ctx = _context_key(graph, pattern, match)
        action_mem = match.get(pattern.action_pid)
        if action_mem is None:
            continue
        counts = context_counts.setdefault(ctx, {})
        for out in _env_outputs(graph, action_mem):
            counts[out] = counts.get(out, 0) + 1

    if not context_counts:
        return 0.0

    total_w = sum(sum(c.values()) for c in context_counts.values())
    weighted_h = 0.0
    for counts in context_counts.values():
        w = float(sum(counts.values()))
        h = -sum(
            (c / w) * math.log(c / w, base)
            for c in counts.values()
            if c > 0
        )
        weighted_h += h * w
    return weighted_h / total_w if total_w > 0 else 0.0


def _context_key(graph: nx.MultiDiGraph, pattern: Pattern, match: Match) -> str:
    parts = []
    for pnode in sorted(pattern.nodes, key=lambda n: n.pid):
        mem = match.get(pnode.pid)
        if mem is None:
            continue
        data = graph.nodes[mem]
        parts.append(f"{data.get('type')}:{data.get('label')}")
    return "|".join(parts)


def _env_outputs(graph: nx.MultiDiGraph, action_node: str) -> list[str]:
    outputs = []
    for obs in _successors(graph, action_node, "act_obs"):
        for rew in _successors(graph, obs, "obs_rew"):
            for done in _successors(graph, rew, "rew_done"):
                outputs.append(
                    f"obs:{graph.nodes[obs].get('label')}"
                    f"|rew:{graph.nodes[rew].get('label')}"
                    f"|done:{graph.nodes[done].get('label')}"
                )
    return outputs


def _successors(graph: nx.MultiDiGraph, node: str, role: str) -> list[str]:
    return [
        tgt
        for _, tgt, d in graph.out_edges(node, data=True)
        if d.get("type") == "N"
        and d.get("role") == role
        and graph.nodes[tgt].get("type") in MEMORY_TYPES
        and not graph.nodes[tgt].get("is_pattern")
    ]


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_object(support: int, size: int, h: float) -> float:
    """support / (sqrt(size) * (1 + h)) — rewards support, small size, low H."""
    return support / (size ** 0.5 * (1.0 + h))


# ── Candidate ─────────────────────────────────────────────────────────────────

@dataclass
class ObjectCandidate:
    pattern: Pattern
    matches: list[Match]
    support: int
    env_h: float
    score: float

    def to_row(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern.desc(),
            "size": self.pattern.size,
            "support": self.support,
            "env_entropy": round(self.env_h, 6),
            "score": round(self.score, 4),
        }


# ── Specialization ────────────────────────────────────────────────────────────

def seed_patterns() -> list[Pattern]:
    """Universal action object — the starting point."""
    return [Pattern(
        nodes=(PatternNode(pid="a0", match_type="act"),),
        edges=(),
        action_pid="a0",
    )]


def specialize(
    graph: nx.MultiDiGraph,
    pattern: Pattern,
    matches: list[Match],
) -> list[Pattern]:
    """Generate next-level patterns from parent.

    Two moves:
    1. Label-specialize any wildcard node (one child per distinct label seen).
    2. Add a predecessor obs before the action (if none exists yet).
    """
    results: list[Pattern] = []

    # 1. Label specialization
    for pnode in pattern.nodes:
        if pnode.match_label is not None:
            continue
        labels = sorted({
            str(graph.nodes[m[pnode.pid]].get("label"))
            for m in matches
            if pnode.pid in m
        })
        for label in labels:
            new_nodes = tuple(
                PatternNode(pid=n.pid, match_type=n.match_type, match_label=label)
                if n.pid == pnode.pid else n
                for n in pattern.nodes
            )
            results.append(Pattern(nodes=new_nodes, edges=pattern.edges, action_pid=pattern.action_pid))

    # 2. Extend: add predecessor obs before action (once per pattern)
    has_obs_pred = any(
        e.to_pid == pattern.action_pid and e.role == "next_action"
        for e in pattern.edges
    )
    if not has_obs_pred:
        obs_pid = f"o{len(pattern.nodes)}"
        results.append(Pattern(
            nodes=pattern.nodes + (PatternNode(pid=obs_pid, match_type="obs"),),
            edges=pattern.edges + (PatternEdge(from_pid=obs_pid, to_pid=pattern.action_pid, role="next_action"),),
            action_pid=pattern.action_pid,
        ))

    return results


# ── Generator ─────────────────────────────────────────────────────────────────

def generate_objects(
    graph: nx.MultiDiGraph,
    *,
    max_depth: int = 5,
    min_support: int = 3,
    beam_width: int = 30,
) -> tuple[float, list[ObjectCandidate]]:
    """BFS beam search through pattern space.

    Returns (baseline_entropy, candidates) sorted by score descending.
    Each candidate is evaluated exactly once.
    """
    # baseline: universal action
    baseline_pattern = seed_patterns()[0]
    baseline_matches = match_pattern(graph, baseline_pattern)
    baseline_h = env_entropy(graph, baseline_pattern, baseline_matches)

    baseline_candidate = ObjectCandidate(
        pattern=baseline_pattern,
        matches=baseline_matches,
        support=len(baseline_matches),
        env_h=baseline_h,
        score=score_object(len(baseline_matches), baseline_pattern.size, baseline_h),
    )

    all_candidates: list[ObjectCandidate] = [baseline_candidate]
    seen: set[str] = {baseline_pattern.desc()}

    # frontier: patterns with H > 0 that still have room to improve
    frontier: list[tuple[Pattern, list[Match]]] = (
        [(baseline_pattern, baseline_matches)] if baseline_h > 1e-9 else []
    )

    for _depth in range(max_depth):
        if not frontier:
            break

        next_generation: list[ObjectCandidate] = []
        for pattern, matches in frontier:
            for child in specialize(graph, pattern, matches):
                desc = child.desc()
                if desc in seen:
                    continue
                seen.add(desc)
                child_matches = match_pattern(graph, child)
                if len(child_matches) < min_support:
                    continue
                child_h = env_entropy(graph, child, child_matches)
                child_sc = score_object(len(child_matches), child.size, child_h)
                next_generation.append(ObjectCandidate(
                    pattern=child,
                    matches=child_matches,
                    support=len(child_matches),
                    env_h=child_h,
                    score=child_sc,
                ))

        next_generation.sort(key=lambda c: -c.score)
        all_candidates.extend(next_generation)

        # beam: only expand patterns that still have uncertainty
        frontier = [
            (c.pattern, c.matches)
            for c in next_generation[:beam_width]
            if c.env_h > 1e-9
        ]

    all_candidates.sort(key=lambda c: (-c.score, c.env_h, c.pattern.size))
    return baseline_h, all_candidates


# ── Main ──────────────────────────────────────────────────────────────────────

def main(batch_dir: Path | None = None) -> None:
    batch_dir = DEFAULT_BATCH_DIR if batch_dir is None else batch_dir
    print(f"Loading batch from {batch_dir} ...", file=sys.stderr)
    graph, join_stats = join_batch_runs(batch_dir)
    print(f"  {join_stats.runs} runs, {join_stats.memory_nodes} memory nodes", file=sys.stderr)

    baseline_h, candidates = generate_objects(graph)

    output = {
        "baseline_action_entropy": round(baseline_h, 6),
        "object_count": len(candidates),
        "objects": [c.to_row() for c in candidates],
    }
    print(json.dumps(output, indent=2))

    # human-readable summary
    print("\n--- Object Generator Summary ---", file=sys.stderr)
    print(f"Baseline H(env_out | action): {baseline_h:.4f}", file=sys.stderr)
    print(f"{'Rank':>4}  {'Score':>8}  {'Support':>7}  {'Size':>4}  {'H':>8}  Pattern", file=sys.stderr)
    for rank, c in enumerate(candidates[:20], 1):
        print(
            f"{rank:>4}  {c.score:>8.2f}  {c.support:>7}  {c.pattern.size:>4}  "
            f"{c.env_h:>8.4f}  {c.pattern.desc()}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    batch_dir_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(batch_dir_arg)
