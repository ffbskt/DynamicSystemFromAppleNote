from __future__ import annotations

import argparse
from pathlib import Path

from .transition_graph import context_by_obs, load_json, memory_to_transition_graph, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full transition graph and neighbor context JSON.")
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--current-obs", required=True)
    parser.add_argument("--graph-out", type=Path, required=True)
    parser.add_argument("--context-out", type=Path, required=True)
    args = parser.parse_args()

    current_obs = int(args.current_obs) if str(args.current_obs).isdigit() else args.current_obs
    graph = memory_to_transition_graph(load_json(args.memory))
    context = context_by_obs(graph, current_obs)
    write_json(args.graph_out, graph)
    write_json(args.context_out, context)
    print(f"graph: {args.graph_out}")
    print(f"context: {args.context_out}")


if __name__ == "__main__":
    main()

