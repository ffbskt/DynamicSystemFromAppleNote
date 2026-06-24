"""
reward_pattern_extractor.py

Two local reward signals lead to ONE-EDGE novelty:

  first_visit   +0.5 once per new obs label, then 0
  path_reward   +1/len once per (obs_i, obs_j) shortest improvement, then 0

The main claim: there exist action-graph configurations (subgraph patterns)
that produce EXACTLY one path to each reward. After that path is traversed,
the same pattern produces reward=0. Finding these configurations automatically
(without hardcoding) is the goal.

En nodes and count nodes follow CONCEPT_01 semantics:
  source -N-> En(act=A) -N-> target
  En     -N-> count(n / loop)

Wildcard variables:
  $X     any obs (free wildcard)
  $X1    bound: once assigned a concrete obs, stays the same in this pattern
  $X2    a different bound variable
  ne=X1  constraint: this node's label != bound variable X1

Two states per reward pattern:
  A: target node has is_new=True  → rew_ann=0.5  (first occurrence)
  B: target node has is_new=False → rew_ann=0.0  (revisit)

No ambiguity rule (from CONCEPT_01):
  If one pattern leads to both rew=0.5 and rew=0, split into A and B.
  Use is_new constraint on the target wildcard node.

Algorithm:
  1. Annotate memory: each obs node gets novelty_rew attribute
  2. Extract (obs_prev, act, obs_next, novelty_rew) triples from memory
  3. Group by action label
  4. For each action: abstractify → check ambiguity → build En-count patterns
  5. Detect loops (consecutive same-action triples all rewarded)
  6. Verify: each pattern is unambiguous and matches its expected reward

Files produced in Part A (manual, hand-verified):
  See build_example_patterns() — three patterns, one for each case.

Part B (automatic extraction from memory):
  See extract_patterns(memory_graph, first_visit_nodes).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_DIR / "run"
for _p in (str(PROJECT_DIR), str(RUN_DIR), str(Path(__file__).parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from joined_memory import MEMORY_TYPES   # noqa: E402


# ── CONCEPT_01 node / edge builders ──────────────────────────────────────────

def obs_wildcard(name: str, *, is_new: bool | None = None, ne: str | None = None,
                  is_loop_var: bool = False) -> dict[str, Any]:
    """Attributes for a wildcard obs pattern node."""
    return {
        "label": name,
        "type": "obs",
        "wildcard": True,
        "binding": name,          # $X1 binds once and holds that value
        "is_new": is_new,         # True=first-visit, False=revisit, None=don't care
        "ne": ne,                  # label must != bound variable named here
        "is_loop_var": is_loop_var,
    }


def en_node(name: str, action: str) -> dict[str, Any]:
    """Attributes for an edge-node (transition object, CONCEPT_01 style)."""
    return {"label": "En", "type": "En", "action": action, "id": name}


def count_node(value: str) -> dict[str, Any]:
    """Attributes for a count/multiplicity node."""
    return {"label": value, "type": "count"}


def rew_ann_node(value: float) -> dict[str, Any]:
    """Attributes for a reward annotation node."""
    return {"label": str(value), "type": "rew_ann", "reward": value}


# ── PART A: MANUAL EXAMPLES ───────────────────────────────────────────────────

def build_first_visit_step_pattern(action: str = "2") -> nx.DiGraph:
    """
    Single-step first-visit reward pattern.

    $X -N-> En(act=A) -N-> $X1 (is_new=True)
    En -N-> count(1)
    $X1 -N-> rew_ann(0.5)

    Meaning: from any obs, take action A, land on a NEW obs → earn 0.5.
    No ambiguity: $X1 carries is_new=True constraint.
    """
    g = nx.DiGraph()
    g.add_node("$X",          **obs_wildcard("$X"))
    g.add_node(f"En_{action}", **en_node(f"En_{action}", action))
    g.add_node("$X1",         **obs_wildcard("$X1", is_new=True))
    g.add_node("cnt",          **count_node("1"))
    g.add_node("rew",          **rew_ann_node(0.5))

    g.add_edge("$X",          f"En_{action}", type="N")
    g.add_edge(f"En_{action}", "$X1",          type="N")
    g.add_edge(f"En_{action}", "cnt",           type="N")
    g.add_edge("$X1",          "rew",           type="N")
    return g


def build_revisit_step_pattern(action: str = "2") -> nx.DiGraph:
    """
    Single-step revisit (no reward) pattern — split from first_visit to avoid ambiguity.

    $X1 (is_new=False) -N-> En(act=A) -N-> $X2 (is_new=False OR ne=$X1 for wall)
    En  -N-> count(1)
    $X2 -N-> rew_ann(0.0)

    Meaning: from a seen obs, take action A, land on a seen obs → earn 0.
    This is the "other side" of the ambiguity resolved by is_new.
    """
    g = nx.DiGraph()
    g.add_node("$X1",         **obs_wildcard("$X1", is_new=False))
    g.add_node(f"En_{action}", **en_node(f"En_{action}", action))
    g.add_node("$X2",         **obs_wildcard("$X2", is_new=False))
    g.add_node("cnt",          **count_node("1"))
    g.add_node("rew",          **rew_ann_node(0.0))

    g.add_edge("$X1",          f"En_{action}", type="N")
    g.add_edge(f"En_{action}",  "$X2",          type="N")
    g.add_edge(f"En_{action}",  "cnt",           type="N")
    g.add_edge("$X2",           "rew",           type="N")
    return g


def build_first_visit_loop_pattern(action: str = "2") -> nx.DiGraph:
    """
    Loop first-visit reward pattern.

    ($X1<loop_var>) -N-> En(act=A) -N-> $X2 (is_new=True, ne=X1)
    En   -N-> count(loop)
    $X2  -N-> $X1   [loop back: $X1 takes value of $X2 next iteration]
    $X2  -N-> rew_ann(0.5)

    Meaning: keep taking action A. Each step lands on a DIFFERENT, NEW obs.
    The loop continues as long as every new obs is truly new.
    Each iteration earns 0.5.

    Example trace: obs:0 → R → obs:1(new,+0.5) → R → obs:2(new,+0.5) → R → obs:3(new,+0.5)
    """
    g = nx.DiGraph()
    g.add_node("$X1",         **obs_wildcard("$X1", is_loop_var=True))
    g.add_node(f"En_{action}", **en_node(f"En_{action}", action))
    g.add_node("$X2",         **obs_wildcard("$X2", is_new=True, ne="X1"))
    g.add_node("cnt",          **count_node("loop"))
    g.add_node("rew",          **rew_ann_node(0.5))

    g.add_edge("$X1",          f"En_{action}", type="N")
    g.add_edge(f"En_{action}",  "$X2",          type="N")
    g.add_edge(f"En_{action}",  "cnt",           type="N")
    g.add_edge("$X2",           "rew",           type="N")
    g.add_edge("$X2",           "$X1",           type="N", role="loop_back")
    return g


def build_exhausted_loop_pattern(action: str = "2") -> nx.DiGraph:
    """
    Same loop action, but all reachable obs are now seen → reward = 0.

    ($X1<loop_var>) -N-> En(act=A) -N-> $X2 (is_new=False)
    En   -N-> count(loop)
    $X2  -N-> $X1   [loop back]
    $X2  -N-> rew_ann(0.0)

    This is the "after first_visit_loop is exhausted" counterpart.
    Adding it to the action graph alongside the first-visit pattern makes
    the full two-state reward model explicit.
    """
    g = nx.DiGraph()
    g.add_node("$X1",         **obs_wildcard("$X1", is_loop_var=True))
    g.add_node(f"En_{action}", **en_node(f"En_{action}", action))
    g.add_node("$X2",         **obs_wildcard("$X2", is_new=False))
    g.add_node("cnt",          **count_node("loop"))
    g.add_node("rew",          **rew_ann_node(0.0))

    g.add_edge("$X1",          f"En_{action}", type="N")
    g.add_edge(f"En_{action}",  "$X2",          type="N")
    g.add_edge(f"En_{action}",  "cnt",           type="N")
    g.add_edge("$X2",           "rew",           type="N")
    g.add_edge("$X2",           "$X1",           type="N", role="loop_back")
    return g


def build_example_patterns(action: str = "2") -> dict[str, nx.DiGraph]:
    """All four example patterns for action A, keyed by descriptive name."""
    return {
        f"first_visit_step_{action}":   build_first_visit_step_pattern(action),
        f"revisit_step_{action}":       build_revisit_step_pattern(action),
        f"first_visit_loop_{action}":   build_first_visit_loop_pattern(action),
        f"exhausted_loop_{action}":     build_exhausted_loop_pattern(action),
    }


# ── pattern graph summary ─────────────────────────────────────────────────────

def pattern_to_text(g: nx.DiGraph) -> list[str]:
    """Human-readable edge list for a pattern graph."""
    lines = []
    for src, tgt, data in g.edges(data=True):
        src_d = g.nodes[src]
        tgt_d = g.nodes[tgt]
        role = f"({data['role']})" if data.get("role") else ""
        src_label = src_d.get("label", src)
        tgt_label = tgt_d.get("label", tgt)
        src_ann = _node_ann(src_d)
        tgt_ann = _node_ann(tgt_d)
        lines.append(f"  {src_label}{src_ann} -N{role}-> {tgt_label}{tgt_ann}")
    return sorted(lines)


def _node_ann(d: dict[str, Any]) -> str:
    parts = []
    if d.get("type") == "En":    parts.append(f"act={d.get('action')}")
    if d.get("is_new") is True:  parts.append("NEW")
    if d.get("is_new") is False: parts.append("SEEN")
    if d.get("ne"):              parts.append(f"≠{d['ne']}")
    if d.get("is_loop_var"):     parts.append("loop_var")
    if d.get("type") == "count": parts.append(f"count={d.get('label')}")
    if d.get("type") == "rew_ann": parts.append(f"r={d.get('reward')}")
    return f"[{', '.join(parts)}]" if parts else ""


# ── PART B: AUTOMATIC EXTRACTION ──────────────────────────────────────────────
# The algorithm transfers concrete memory subgraphs into abstract patterns.
# Key operation: abstractify(subgraph) = replace obs labels with $X/$X1/$X2.

@dataclass
class ConcreteTriple:
    """One (obs_prev, act, obs_next) step extracted from memory."""
    obs_src: str       # node id
    obs_dst: str       # node id
    act_node: str      # node id
    src_label: str     # concrete obs label e.g. "3"
    dst_label: str     # concrete obs label e.g. "5"
    act_label: str     # action label e.g. "2"
    novelty_rew: float  # 0.5 or 0.0
    step: int


@dataclass
class ExtractedPattern:
    """A discovered pattern with its statistics."""
    name: str
    graph: nx.DiGraph
    action: str
    is_loop: bool
    expected_reward: float
    support: int         # number of matching triples in memory
    ambiguous: bool      # resolved by is_new splitting?
    description: str


def annotate_memory_novelty(
    memory_graph: nx.MultiDiGraph,
    first_visit_nodes: set[str] | None = None,
) -> None:
    """
    Tag every obs node with novelty_rew:
      0.5 if this node was the first occurrence of its obs label
      0.0 otherwise

    Prefers the `is_first_visit` attribute baked in at record time.
    Falls back to the `first_visit_nodes` set when the attribute is absent.
    """
    for node, data in memory_graph.nodes(data=True):
        if data.get("type") == "obs" and not data.get("is_pattern"):
            if "is_first_visit" in data:
                data["novelty_rew"] = 0.5 if data["is_first_visit"] else 0.0
            elif first_visit_nodes is not None:
                data["novelty_rew"] = 0.5 if node in first_visit_nodes else 0.0
            else:
                data["novelty_rew"] = 0.0


def extract_step_triples(memory_graph: nx.MultiDiGraph) -> list[ConcreteTriple]:
    """Extract all (obs_src → act → obs_dst) triples from memory."""
    triples = []
    for obs_src, src_data in memory_graph.nodes(data=True):
        if src_data.get("type") != "obs" or src_data.get("is_pattern"):
            continue
        for act_node in _succ_role(memory_graph, obs_src, "next_action"):
            act_label = str(memory_graph.nodes[act_node].get("label"))
            for obs_dst in _succ_role(memory_graph, act_node, "act_obs"):
                dst_data = memory_graph.nodes[obs_dst]
                if dst_data.get("type") != "obs" or dst_data.get("is_pattern"):
                    continue
                triples.append(ConcreteTriple(
                    obs_src=obs_src,
                    obs_dst=obs_dst,
                    act_node=act_node,
                    src_label=str(src_data.get("label")),
                    dst_label=str(dst_data.get("label")),
                    act_label=act_label,
                    novelty_rew=float(dst_data.get("novelty_rew", 0.0)),
                    step=int(dst_data.get("step", 0)),
                ))
    return triples


def abstractify_triple(triple: ConcreteTriple) -> dict[str, str]:
    """
    Replace concrete obs labels with wildcards.

    Rule (transfer + relabel from memory, CONCEPT_01 style):
      - Each concrete obs node becomes $X or $X1, $X2 (fresh per new value).
      - If obs_src == obs_dst (wall collision) → both become $X1 (BOUND SAME).
      - If obs_src != obs_dst (moved) → $X (source, free) and $X1 (destination, bound).
    """
    if triple.src_label == triple.dst_label:
        return {"src": "$X1", "dst": "$X1", "wall": True}
    return {"src": "$X", "dst": "$X1", "wall": False}


def find_consecutive_loops(
    triples: list[ConcreteTriple],
    act_label: str,
) -> list[list[ConcreteTriple]]:
    """
    Find chains where the same action was taken consecutively,
    each step landing on a different, rewarded obs.

    Transfer logic: sequence obs_a → act → obs_b → act → obs_c → ...
    becomes the loop pattern $X1<loop_var> -En(act)-> $X2 (ne=X1) loop_back.
    """
    rewarded = [t for t in triples if t.act_label == act_label and t.novelty_rew > 0]
    by_dst: dict[str, ConcreteTriple] = {t.obs_dst: t for t in rewarded}
    by_src: dict[str, ConcreteTriple] = {t.obs_src: t for t in rewarded}

    visited: set[str] = set()
    chains: list[list[ConcreteTriple]] = []

    for t in sorted(rewarded, key=lambda x: x.step):
        if t.obs_src in visited:
            continue
        # grow chain forward
        chain = [t]
        current = t
        while True:
            nxt = by_src.get(current.obs_dst)
            if nxt is None or nxt.obs_src in visited:
                break
            chain.append(nxt)
            visited.add(nxt.obs_src)
            current = nxt

        if len(chain) >= 2:
            chains.append(chain)
            for c in chain:
                visited.add(c.obs_src)

    return chains


def _build_pattern_from_triple(
    act_label: str,
    is_new_constraint: bool | None,
    expected_rew: float,
    ambiguous: bool,
    support: int,
) -> ExtractedPattern:
    """Build one single-step En-count pattern."""
    g = nx.DiGraph()
    g.add_node("$X",          **obs_wildcard("$X"))
    en_id = f"En_{act_label}"
    g.add_node(en_id,          **en_node(en_id, act_label))
    g.add_node("$X1",         **obs_wildcard("$X1", is_new=is_new_constraint))
    g.add_node("cnt",          **count_node("1"))
    g.add_node("rew",          **rew_ann_node(expected_rew))
    g.add_edge("$X",           en_id,  type="N")
    g.add_edge(en_id,          "$X1",  type="N")
    g.add_edge(en_id,          "cnt",  type="N")
    g.add_edge("$X1",          "rew",  type="N")

    cond = "is_new=True" if is_new_constraint else ("is_new=False" if is_new_constraint is False else "any")
    name = f"step_act{act_label}_rew{expected_rew}_{cond}"
    desc = (f"act:{act_label} | $X → En → $X1({cond}) → rew:{expected_rew} "
            f"[support={support}, was_ambiguous={ambiguous}]")
    return ExtractedPattern(name=name, graph=g, action=act_label, is_loop=False,
                             expected_reward=expected_rew, support=support,
                             ambiguous=ambiguous, description=desc)


def _build_loop_from_chain(
    chain: list[ConcreteTriple],
    is_new: bool,
    expected_rew: float,
) -> ExtractedPattern:
    """Build an En-count loop pattern from a chain of consecutive same-action triples."""
    act_label = chain[0].act_label
    g = nx.DiGraph()
    g.add_node("$X1",          **obs_wildcard("$X1", is_loop_var=True))
    en_id = f"En_{act_label}"
    g.add_node(en_id,           **en_node(en_id, act_label))
    g.add_node("$X2",          **obs_wildcard("$X2", is_new=is_new, ne="X1"))
    g.add_node("cnt",           **count_node("loop"))
    g.add_node("rew",           **rew_ann_node(expected_rew))
    g.add_edge("$X1",           en_id,  type="N")
    g.add_edge(en_id,           "$X2",  type="N")
    g.add_edge(en_id,           "cnt",  type="N")
    g.add_edge("$X2",           "rew",  type="N")
    g.add_edge("$X2",           "$X1",  type="N", role="loop_back")

    name = f"loop_act{act_label}_rew{expected_rew}_len{len(chain)}"
    desc = (f"loop: $X1<loop_var> -En(act:{act_label})-> $X2(ne=X1, is_new={is_new}) "
            f"→ rew:{expected_rew} [chain_len={len(chain)}]")
    return ExtractedPattern(name=name, graph=g, action=act_label, is_loop=True,
                             expected_reward=expected_rew, support=len(chain),
                             ambiguous=False, description=desc)


def extract_patterns(
    memory_graph: nx.MultiDiGraph,
    first_visit_nodes: set[str] | None = None,
) -> list[ExtractedPattern]:
    """
    Full extraction pipeline:

    1. Annotate memory with novelty_rew attributes.
    2. Extract all (obs_src, act, obs_dst, rew) triples.
    3. Group by action.
    4. For each action:
       a. Find rewarded vs zero-reward triples.
       b. Check ambiguity (same triple appears with both rewards).
       c. Build single-step patterns (split by is_new if ambiguous).
       d. Find consecutive loops → build loop patterns.
       e. Add exhausted-loop companion (rew=0 version) for any found loop.
    5. Return all patterns, unambiguous.
    """
    annotate_memory_novelty(memory_graph, first_visit_nodes)
    triples = extract_step_triples(memory_graph)
    if not triples:
        return []

    patterns: list[ExtractedPattern] = []
    by_action: dict[str, list[ConcreteTriple]] = {}
    for t in triples:
        by_action.setdefault(t.act_label, []).append(t)

    for act_label, act_triples in sorted(by_action.items()):
        rewarded  = [t for t in act_triples if t.novelty_rew > 0]
        zero_rew  = [t for t in act_triples if t.novelty_rew == 0]

        # ── single-step pattern ──────────────────────────────────────────────
        if rewarded:
            # Ambiguity check: does same (src_label, dst_label) pair appear in both?
            rewarded_pairs = {(t.src_label, t.dst_label) for t in rewarded}
            zero_pairs     = {(t.src_label, t.dst_label) for t in zero_rew}
            ambiguous = bool(rewarded_pairs & zero_pairs)

            if ambiguous:
                # Split: one pattern for first-visit ($X1 is_new=True)
                #        one pattern for revisit ($X1 is_new=False)
                patterns.append(_build_pattern_from_triple(
                    act_label, is_new_constraint=True,
                    expected_rew=0.5, ambiguous=True, support=len(rewarded)))
                patterns.append(_build_pattern_from_triple(
                    act_label, is_new_constraint=False,
                    expected_rew=0.0, ambiguous=True, support=len(zero_rew)))
            else:
                # No ambiguity: a single unambiguous pattern
                patterns.append(_build_pattern_from_triple(
                    act_label, is_new_constraint=None,
                    expected_rew=0.5, ambiguous=False, support=len(rewarded)))

        # ── loop pattern ────────────────────────────────────────────────────
        chains = find_consecutive_loops(act_triples, act_label)
        for chain in chains:
            # First-visit loop
            patterns.append(_build_loop_from_chain(chain, is_new=True, expected_rew=0.5))
            # Exhausted companion (same structure, reward=0) — the "after" state
            patterns.append(_build_loop_from_chain(chain, is_new=False, expected_rew=0.0))

    return patterns


# ── verification ──────────────────────────────────────────────────────────────

def verify_no_ambiguity(patterns: list[ExtractedPattern]) -> list[str]:
    """
    Check that no two patterns for the same action have the same reward annotation.
    Returns list of violation messages (empty = all good).
    """
    violations: list[str] = []
    by_action: dict[str, list[ExtractedPattern]] = {}
    for p in patterns:
        by_action.setdefault(p.action, []).append(p)
    for act, ps in by_action.items():
        # Within one action, non-loop patterns should have different is_new values
        step_ps = [p for p in ps if not p.is_loop]
        if len(step_ps) == 2:
            r0 = step_ps[0].expected_reward
            r1 = step_ps[1].expected_reward
            if r0 == r1:
                violations.append(f"action {act}: two step patterns with same reward {r0}")
        elif len(step_ps) > 2:
            violations.append(f"action {act}: too many step patterns ({len(step_ps)})")
    return violations


# ── helper ────────────────────────────────────────────────────────────────────

def _succ_role(graph: nx.MultiDiGraph, node: str, role: str) -> list[str]:
    return [
        t for _, t, d in graph.out_edges(node, data=True)
        if d.get("type") == "N" and d.get("role") == role
        and graph.nodes[t].get("type") in MEMORY_TYPES
        and not graph.nodes[t].get("is_pattern")
    ]


# ── main: run manual examples + extract from a live agent ─────────────────────

def main() -> None:
    # ── Part A: manual examples ──────────────────────────────────────────────
    print("=== Part A: Manual Examples (action=2, move-right) ===\n")
    examples = build_example_patterns(action="2")
    for name, g in examples.items():
        print(f"Pattern: {name}")
        for line in pattern_to_text(g):
            print(line)
        nodes_summary = {
            n: {k: v for k, v in d.items() if v not in (None, False, True, "")}
            for n, d in g.nodes(data=True)
        }
        rew_node = next((n for n, d in g.nodes(data=True) if d.get("type") == "rew_ann"), None)
        print(f"  → expected reward: {g.nodes[rew_node]['reward'] if rew_node else '?'}")
        print()

    # ── Part B: extract from live agent memory ───────────────────────────────
    print("=== Part B: Extract from Agent Memory ===\n")
    from agent import Agent  # noqa: E402

    agent = Agent(seed=0)
    for _ in range(200):
        agent.step()

    # Collect first-visit node ids in timeline order.
    # Node ids are "obs:N" where N is the global memory counter → sort numerically.
    first_visit_nodes: set[str] = set()
    seen_labels: set[str] = set()
    obs_nodes = [
        (node, data)
        for node, data in agent.memory.graph.nodes(data=True)
        if data.get("type") == "obs" and not data.get("is_pattern")
    ]
    obs_nodes.sort(key=lambda nd: int(nd[0].split(":")[-1]) if nd[0].split(":")[-1].isdigit() else 0)
    for node, data in obs_nodes:
        label = str(data.get("label"))
        if label not in seen_labels:
            seen_labels.add(label)
            first_visit_nodes.add(node)

    patterns = extract_patterns(agent.memory.graph)  # uses is_first_visit node attr

    violations = verify_no_ambiguity(patterns)
    if violations:
        print("AMBIGUITY VIOLATIONS:")
        for v in violations:
            print(f"  ✗ {v}")
    else:
        print("✓ No ambiguity detected across all patterns\n")

    print(f"Extracted {len(patterns)} patterns from {agent.memory.node_count} memory nodes:\n")
    for p in patterns:
        print(f"  [{'+' if p.expected_reward > 0 else ' '}] {p.description}")
        for line in pattern_to_text(p.graph):
            print(f"       {line.strip()}")
        print()

    # JSON dump for inspection
    result = {
        "memory_nodes": agent.memory.node_count,
        "first_visit_count": len(first_visit_nodes),
        "patterns": [
            {
                "name": p.name,
                "action": p.action,
                "is_loop": p.is_loop,
                "expected_reward": p.expected_reward,
                "support": p.support,
                "ambiguous_before_split": p.ambiguous,
                "description": p.description,
            }
            for p in patterns
        ],
        "ambiguity_violations": violations,
    }
    print("=== JSON Summary ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
