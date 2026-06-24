from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from paths import build_memory_family, expand_path, expand_path_dfs, family_stats, loop_stats
from vis import visualize_glued_graph

JSON_PATH = PROJECT_DIR / "collorizing" / "last_run.json"
OUT_DIR = PROJECT_DIR / "paths" / "png"


def path_text(graph: nx.DiGraph, path: list[str]) -> str:
    return "->".join(str(graph.nodes[node].get("label", node)) for node in path)


def main() -> None:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    memory_nodes = data["memory_graph"]["nodes"]
    memory_edges = data["memory_graph"]["edges"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for policy in ["global_merge", "context_subpath"]:
        graph = build_memory_family(memory_nodes, memory_edges, limit=100, policy=policy)
        png = OUT_DIR / f"memory_first100_{policy}.png"
        visualize_glued_graph(graph, png, title=f"first 100 memory nodes: {policy}", figsize=(26, 18))
        print(f"{policy} png: {png}")
        print(f"{policy} stats: {family_stats(graph)}")
        loops = loop_stats(graph)
        print(f"{policy} loop count: {len(loops)}")
        for loop in loops[:30]:
            print(f"loop {loop['id']}: body={loop['body']} count={loop['count']} members={loop['members']} contained={loop['contained']}")

        print(f"{policy} random expand_path:")
        for index, item in enumerate(expand_path(graph, runs=10, max_length=120, seed=11), start=1):
            print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")

        dfs_paths = expand_path_dfs(graph, max_length=120)
        print(f"{policy} dfs count: {len(dfs_paths)}")
        if len(dfs_paths) < 3000:
            for index, item in enumerate(dfs_paths, start=1):
                print(f"{index}) {path_text(graph, item['path'])} p={item['probability']:.8g}")
        else:
            print(f"{policy} dfs skipped: {len(dfs_paths)} >= 3000")


if __name__ == "__main__":
    main()
