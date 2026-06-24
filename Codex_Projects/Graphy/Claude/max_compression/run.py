"""
run.py

Main compression loop.

Each outer iteration:
  1. Run action_graph for N_INNER steps → build memory
  2. Generate M candidate compressed graphs via transformer
  3. Score each candidate (path_r + obs_r + compress_r)
  4. Select best → new action_graph for next iteration
  5. Log + save results

The loop is a graph-transformation pipeline:
  action_graph → execute → memory → transform → candidates → score → best_action_graph

All steps use the shared executor and env graph.
No hardcoded rules — everything reads from the graphs.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "run"))

from .env_as_graph import build_env_graph, self_check
from .executor import (
    execute_step, build_initial_action_graph, initial_env_state,
)
from .compression import (
    build_compressed_action_graph, compression_ratio,
)
from .transformer import generate_candidates
from .scorer import score_as_policy, sample_obs_pairs, path_reward, obs_reward
from .graph_types import verify_graph

# ── config ────────────────────────────────────────────────────────────────────

N_OUTER     = 8      # compression iterations
N_INNER     = 400    # steps per iteration to build memory
N_SCORE     = 200    # steps to score each candidate
N_CANDS     = 12     # candidate compressed graphs per iteration
SEED        = 42


# ── iteration ─────────────────────────────────────────────────────────────────

def run_iteration(
    action_graph: nx.MultiDiGraph,
    env_graph: nx.MultiDiGraph,
    rng: random.Random,
    iteration: int,
) -> dict:
    """
    One outer iteration: explore → compress → score → select.
    Returns iteration data dict.
    """
    t0 = time.perf_counter()

    # Phase 1: exploration — build memory with current action graph
    memory = nx.MultiDiGraph()
    env_state = initial_env_state()
    counter = [0]
    seen_obs: set[str] = set()
    total_env_r = 0.0

    for _ in range(N_INNER):
        memory, env_state, rew = execute_step(
            action_graph, memory, env_graph, env_state, rng, counter, seen_obs
        )
        total_env_r += rew

    obs_found = sorted(seen_obs, key=lambda x: int(x) if x.isdigit() else x)
    obs_pairs = sample_obs_pairs(memory, rng, n=10)

    # Phase 2: generate candidate compressed graphs
    candidates = generate_candidates(memory, rng, n_candidates=N_CANDS)

    # Also include the statistically-derived compressed graph
    stat_compressed = build_compressed_action_graph(memory)
    candidates.append((stat_compressed, {"pattern_name": "statistical", "policy": "count_weighted",
                                          "nodes": len(stat_compressed.nodes),
                                          "edges": len(stat_compressed.edges)}))

    # Phase 3: score each candidate
    scored = []
    for cand, meta in candidates:
        score = score_as_policy(cand, env_graph, memory, rng, n_steps=N_SCORE, obs_pairs=obs_pairs)
        scored.append((score["total_score"], cand, meta, score))

    scored.sort(key=lambda x: -x[0])
    best_score, best_cand, best_meta, best_breakdown = scored[0]

    elapsed = round(time.perf_counter() - t0, 2)

    result = {
        "iteration": iteration,
        "memory_nodes": len(memory.nodes),
        "memory_edges": len(memory.edges),
        "obs_discovered": len(obs_found),
        "obs_labels": obs_found,
        "env_reward": round(total_env_r, 2),
        "action_graph_nodes": len(action_graph.nodes),
        "action_graph_edges": len(action_graph.edges),
        "candidates_scored": len(scored),
        "best_score": round(best_score, 4),
        "best_meta": best_meta,
        "best_breakdown": best_breakdown,
        "best_candidate_nodes": len(best_cand.nodes),
        "compression_ratio": round(compression_ratio(best_cand, memory), 4),
        "all_scores": [
            {"score": round(s, 4), "meta": m, "breakdown": b}
            for s, _, m, b in scored
        ],
        "elapsed_sec": elapsed,
    }

    return result, best_cand


# ── main ──────────────────────────────────────────────────────────────────────

def run(output_dir: Path | None = None) -> None:
    out_dir = Path(__file__).parent / "results" if output_dir is None else output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)

    # Build env graph (once — encodes the whole environment)
    env_graph = build_env_graph()
    self_check(env_graph)  # semantic verification

    print(f"Env graph: {len(env_graph.nodes)} nodes, {len(env_graph.edges)} edges")
    print(f"Outer iterations: {N_OUTER}, inner steps: {N_INNER}, score steps: {N_SCORE}")
    print(f"{'Iter':>4}  {'MemN':>5}  {'Obs':>4}  {'EnvR':>5}  "
          f"{'ActN':>4}  {'CmprR':>6}  {'BestScore':>9}  {'BestPattern':>20}  {'Elapsed':>7}")
    print("-" * 90)

    action_graph = build_initial_action_graph(seed=SEED)
    all_results = []

    for i in range(N_OUTER):
        result, best_cand = run_iteration(action_graph, env_graph, rng, iteration=i)
        all_results.append(result)

        print(
            f"{i:>4}  {result['memory_nodes']:>5}  {result['obs_discovered']:>4}  "
            f"{result['env_reward']:>5.1f}  {result['action_graph_nodes']:>4}  "
            f"{result['compression_ratio']:>6.3f}  {result['best_score']:>9.4f}  "
            f"{result['best_meta'].get('pattern_name','?'):>20}  "
            f"{result['elapsed_sec']:>6.1f}s"
        )

        # Semantic check on the best candidate
        violations = verify_graph(best_cand, f"iter{i}_best")
        if violations:
            print(f"  ⚠ {len(violations)} semantic violations in best candidate")

        # The best candidate becomes the new action graph
        action_graph = best_cand

        # Save per-iteration JSON
        iter_path = out_dir / f"iter_{i:02d}.json"
        iter_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Final summary
    summary = {
        "config": {
            "N_OUTER": N_OUTER, "N_INNER": N_INNER,
            "N_SCORE": N_SCORE, "N_CANDS": N_CANDS, "SEED": SEED,
        },
        "iterations": all_results,
        "final_action_graph_nodes": len(action_graph.nodes),
        "final_action_graph_edges": len(action_graph.edges),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    run()
