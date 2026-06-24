from __future__ import annotations

import sys
import unittest
from pathlib import Path

import networkx as nx

RUN_DIR = Path(__file__).resolve().parent
if str(RUN_DIR) not in sys.path:
    sys.path.insert(0, str(RUN_DIR))

from joined_memory import (
    DEFAULT_STATS_PATH,
    MEMORY_TYPES,
    abstraction_level_edge_lines,
    agents_for_observation,
    build_ep_hierarchy_object,
    build_obs_act_pair_hierarchy_object,
    concrete_abstraction_level_subgraph,
    create_one_node_pattern,
    create_one_node_pattern_node,
    env_output_entropy_obs_act_pairs,
    env_output_entropy_unique_nodes,
    follow_stats_path,
    glue_obs_act_pair_patterns,
    glue_one_node_patterns,
    join_batch_runs,
    load_batch_runs,
    node_stats,
    pattern_entropy,
    ranked_state_paths,
    state_path_table,
    transfer_obs_act_pair_edges,
    transfer_memory_edges_to_patterns,
)


BATCH_DIR = RUN_DIR / "last_batch"


class JoinedMemoryTests(unittest.TestCase):
    def test_joined_memory_node_count_equals_separate_graphs(self) -> None:
        runs = load_batch_runs(BATCH_DIR)
        separate_nodes = sum(len(run["memory_graph"]["nodes"]) for run in runs)
        separate_edges = sum(len(run["memory_graph"]["edges"]) for run in runs)

        graph, stats = join_batch_runs(BATCH_DIR)
        memory_nodes = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("type") in MEMORY_TYPES
        ]

        self.assertEqual(stats.runs, 20)
        self.assertEqual(stats.memory_nodes, separate_nodes)
        self.assertEqual(stats.memory_edges, separate_edges)
        self.assertEqual(len(memory_nodes), separate_nodes)

    def test_joined_graph_has_ag_nodes_and_action_birth_links(self) -> None:
        graph, stats = join_batch_runs(BATCH_DIR)
        ag_nodes = [node for node, data in graph.nodes(data=True) if data.get("type") == "AG"]
        ag_action_edges = [
            (source, target)
            for source, target, data in graph.edges(data=True)
            if data.get("type") == "T" and data.get("role") == "AG_action"
        ]

        self.assertEqual(len(ag_nodes), 20)
        self.assertEqual(stats.ag_nodes, 20)
        self.assertEqual(len(ag_action_edges), 400)
        self.assertEqual(stats.ag_action_edges, 400)
        for ag_id in ag_nodes:
            self.assertEqual(sum(1 for source, _ in ag_action_edges if source == ag_id), 20)
        self.assertEqual(graph.nodes["AG1"]["run_id"], "run_00")
        self.assertEqual(graph.nodes["AG20"]["run_id"], "run_19")

    def test_joined_graph_records_action_graph_size_on_ag_nodes(self) -> None:
        runs = load_batch_runs(BATCH_DIR)
        graph, _stats = join_batch_runs(BATCH_DIR)

        for index, run in enumerate(runs, start=1):
            ag_id = f"AG{index}"
            self.assertEqual(graph.nodes[ag_id]["action_graph_nodes"], len(run["action_graph"]["nodes"]))
            self.assertEqual(graph.nodes[ag_id]["action_graph_edges"], len(run["action_graph"]["edges"]))
            self.assertEqual(
                graph.nodes[ag_id]["pattern_size"],
                len(run["action_graph"]["nodes"]) + len(run["action_graph"]["edges"]),
            )

    def test_joined_runs_connect_last_obs_to_next_first_action(self) -> None:
        graph, stats = join_batch_runs(BATCH_DIR)
        inter_run_edges = [
            (source, target, data)
            for source, target, data in graph.edges(data=True)
            if data.get("inter_run")
        ]

        self.assertEqual(stats.inter_run_edges, 19)
        self.assertEqual(len(inter_run_edges), 19)
        for source, target, data in inter_run_edges:
            self.assertEqual(graph.nodes[source]["type"], "obs")
            self.assertEqual(graph.nodes[target]["type"], "act")
            self.assertEqual(data["reset_obs"], "0")

    def test_create_one_node_pattern_uses_ep_semantics(self) -> None:
        self.assertEqual(
            create_one_node_pattern("obs", "3"),
            {"label": "$Ep", "type": "$Ep", "pattern_type": "obs", "pattern_label": "3"},
        )
        self.assertEqual(
            create_one_node_pattern_node("obs", "3"),
            {
                "label": "3",
                "type": "obs",
                "is_pattern": True,
                "pattern_type": "obs",
                "pattern_label": "3",
            },
        )

    def test_glue_creates_one_ea_per_memory_occurrence_and_one_ep_per_pattern(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        memory_nodes = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("type") in MEMORY_TYPES
        ]
        unique_patterns = {
            (data.get("type"), str(data.get("label")))
            for _, data in graph.nodes(data=True)
            if data.get("type") in MEMORY_TYPES
        }

        stats = glue_one_node_patterns(graph)
        ag_to_ea_edges = [
            (source, target)
            for source, target, data in graph.edges(data=True)
            if data.get("type") == "T" and data.get("role") == "AG_Ea"
        ]

        self.assertEqual(stats.ea_nodes, len(memory_nodes))
        self.assertEqual(stats.ep_nodes, len(unique_patterns))
        self.assertEqual(stats.pattern_nodes, len(unique_patterns))
        self.assertEqual(stats.ep_to_pattern_edges, len(unique_patterns))
        self.assertEqual(stats.node_to_ea_edges, len(memory_nodes))
        self.assertEqual(stats.ea_to_ep_edges, len(memory_nodes))
        self.assertEqual(stats.match_edges, len(memory_nodes))
        self.assertFalse(ag_to_ea_edges)

    def test_glue_records_ep_to_pattern_and_memory_to_pattern_match_edges(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        self.assertTrue(
            any(
                source == "Ep:obs:3"
                and target == "Pattern:obs:3"
                and data.get("type") == "T"
                and data.get("role") == "pattern"
                for source, target, data in graph.edges(data=True)
            )
        )
        obs3_match_edges = [
            (source, target)
            for source, target, data in graph.edges(data=True)
            if target == "Pattern:obs:3" and data.get("type") == "M"
        ]
        self.assertEqual(len(obs3_match_edges), node_stats(graph, "obs", "3")["total"])

    def test_ag_nodes_only_point_to_action_births_after_glue(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        ag1_t_edges = [
            (source, target, data)
            for source, target, data in graph.out_edges("AG1", data=True)
            if data.get("type") == "T"
        ]

        self.assertEqual(len(ag1_t_edges), 20)
        self.assertEqual({data["role"] for _, _, data in ag1_t_edges}, {"AG_action"})

    def test_node_stats_counts_obs3_total_and_by_ag_from_links(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        stats = node_stats(graph, "obs", "3")
        direct_by_ag: dict[str, int] = {}
        for node, data in graph.nodes(data=True):
            if data.get("is_pattern") or data.get("type") != "obs" or data.get("label") != "3":
                continue
            ag_id = data["ag_id"]
            direct_by_ag[ag_id] = direct_by_ag.get(ag_id, 0) + 1

        self.assertEqual(stats["total"], sum(direct_by_ag.values()))
        self.assertEqual(stats["by_ag"], dict(sorted(direct_by_ag.items())))

    def test_node_stats_accepts_explicit_default_path(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        implicit = node_stats(graph, "obs", "3")
        explicit = node_stats(graph, "obs", "3", path=DEFAULT_STATS_PATH)

        self.assertEqual(explicit, implicit)

    def test_agents_for_observation_uses_glue_path(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        self.assertEqual(agents_for_observation(graph, "3"), node_stats(graph, "obs", "3")["by_ag"])

    def test_transfer_memory_edges_to_patterns_creates_weighted_pattern_edges(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        stats = transfer_memory_edges_to_patterns(graph)
        edge_data = _pattern_edge_data(graph, "Pattern:obs:1", "Pattern:act:1", "next_action")

        self.assertEqual(stats.memory_edges, 1599)
        self.assertEqual(stats.pattern_edges, 79)
        self.assertEqual(edge_data["weight"], 15)
        self.assertEqual(edge_data["count"], 15)
        self.assertTrue(edge_data["is_pattern_edge"])
        self.assertEqual(edge_data["aggregated_from"], "memory_edges")

    def test_transfer_memory_edges_to_patterns_is_idempotent(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        first = transfer_memory_edges_to_patterns(graph)
        second = transfer_memory_edges_to_patterns(graph)
        edge_data = _pattern_edge_data(graph, "Pattern:obs:1", "Pattern:act:1", "next_action")

        self.assertEqual(first.created_edges, 79)
        self.assertEqual(second.created_edges, 0)
        self.assertEqual(second.updated_edges, 0)
        self.assertEqual(edge_data["weight"], 15)

    def test_build_ep_hierarchy_object_selects_all_ep_nodes_and_links_between_them(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)
        transfer_memory_edges_to_patterns(graph)

        stats = build_ep_hierarchy_object(graph)
        subgraph = concrete_abstraction_level_subgraph(graph, stats.ep_node)
        edge_data = _pattern_edge_data(subgraph, "Ep:obs:1", "Ep:act:1", "next_action")

        self.assertEqual(stats.selected_nodes, 21)
        self.assertEqual(stats.selected_edges, 79)
        self.assertEqual(stats.node_to_ea_edges, 21)
        self.assertEqual(stats.ea_to_ep_edges, 1)
        self.assertEqual(stats.ep_to_pattern_edges, 21)
        self.assertEqual(subgraph.number_of_nodes(), 21)
        self.assertEqual(edge_data["weight"], 15)
        self.assertEqual(edge_data["aggregated_from"], "pattern_edges")

    def test_abstraction_level_edge_lines_prints_labels(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)
        transfer_memory_edges_to_patterns(graph)
        stats = build_ep_hierarchy_object(graph)

        lines = abstraction_level_edge_lines(graph, stats.ep_node, limit=3)

        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("Ep:"))
        self.assertIn("weight=", lines[0])

    def test_pattern_entropy_is_zero_for_single_path(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("b", label="b", type="node")
        graph.add_node("c", label="c", type="node")
        graph.add_edge("a", "b", type="N", weight=1)
        graph.add_edge("b", "c", type="N", weight=1)

        stats = pattern_entropy(graph)

        self.assertEqual(stats.total_entropy, 0.0)
        self.assertEqual(stats.decision_nodes, 0)

    def test_pattern_entropy_counts_branch_uncertainty(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("b", label="b", type="node")
        graph.add_node("c", label="c", type="node")
        graph.add_edge("a", "b", type="N", weight=1)
        graph.add_edge("a", "c", type="N", weight=1)

        stats = pattern_entropy(graph)

        self.assertAlmostEqual(stats.total_entropy, 1.0)
        self.assertEqual(stats.decision_nodes, 1)

    def test_pattern_entropy_uses_edge_weights(self) -> None:
        graph = nx.MultiDiGraph()
        graph.add_node("a", label="a", type="node")
        graph.add_node("b", label="b", type="node")
        graph.add_node("c", label="c", type="node")
        graph.add_edge("a", "b", type="N", weight=3)
        graph.add_edge("a", "c", type="N", weight=1)

        stats = pattern_entropy(graph)

        self.assertAlmostEqual(stats.total_entropy, 0.8112781244591328)

    def test_pattern_entropy_on_hierarchy_object_has_decision_nodes(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)
        transfer_memory_edges_to_patterns(graph)
        hierarchy = build_ep_hierarchy_object(graph)

        stats = pattern_entropy(graph, hierarchy.ep_node)

        self.assertGreater(stats.total_entropy, 0.0)
        self.assertGreater(stats.decision_nodes, 0)
        self.assertIn("Ep:act:1", stats.by_node)

    def test_glue_obs_act_pair_patterns_creates_one_ea_per_next_action_edge(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)

        stats = glue_obs_act_pair_patterns(graph)

        self.assertEqual(stats.pair_ep_nodes, 39)
        self.assertEqual(stats.pattern_nodes, 78)
        self.assertEqual(stats.pattern_edges, 39)
        self.assertEqual(stats.ea_nodes, 399)
        self.assertEqual(stats.ep_to_pattern_edges, 78)
        self.assertEqual(stats.node_to_ea_edges, 798)
        self.assertEqual(stats.ea_to_ep_edges, 399)
        self.assertEqual(stats.match_edges, 798)
        self.assertEqual(stats.matched_memory_edges, 399)

    def test_transfer_obs_act_pair_edges_creates_weighted_pair_transitions(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_obs_act_pair_patterns(graph)

        first = transfer_obs_act_pair_edges(graph)
        second = transfer_obs_act_pair_edges(graph)
        edge_data = _pattern_edge_data(
            graph,
            "Ep:pair:obs:0:act:1",
            "Ep:pair:obs:4:act:3",
            "pair_next",
        )

        self.assertEqual(first.memory_edges, 398)
        self.assertEqual(first.pattern_edges, 105)
        self.assertEqual(first.created_edges, 105)
        self.assertEqual(second.created_edges, 0)
        self.assertEqual(second.updated_edges, 0)
        self.assertEqual(edge_data["weight"], 24)
        self.assertEqual(edge_data["aggregated_from"], "pair_memory_edges")

    def test_pair_hierarchy_object_selects_pair_eps_and_prints_edges(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_obs_act_pair_patterns(graph)
        transfer_obs_act_pair_edges(graph)

        stats = build_obs_act_pair_hierarchy_object(graph)
        lines = abstraction_level_edge_lines(graph, stats.ep_node, limit=3)

        self.assertEqual(stats.selected_nodes, 39)
        self.assertEqual(stats.selected_edges, 105)
        self.assertEqual(stats.node_to_ea_edges, 39)
        self.assertEqual(stats.ea_to_ep_edges, 1)
        self.assertEqual(stats.ep_to_pattern_edges, 39)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("Ep:pair:"))
        self.assertIn("role=pair_next", lines[0])

    def test_pair_hierarchy_reduces_weighted_main_movement_entropy(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)
        transfer_memory_edges_to_patterns(graph)
        one_node_hierarchy = build_ep_hierarchy_object(graph)
        glue_obs_act_pair_patterns(graph)
        transfer_obs_act_pair_edges(graph)
        pair_hierarchy = build_obs_act_pair_hierarchy_object(graph)

        one_node_entropy = pattern_entropy(graph, one_node_hierarchy.ep_node, roles={"act_obs", "next_action"})
        pair_entropy = pattern_entropy(graph, pair_hierarchy.ep_node)

        self.assertLess(pair_entropy.weighted_entropy, one_node_entropy.weighted_entropy)
        self.assertLess(pair_entropy.mean_entropy, one_node_entropy.mean_entropy)

    def test_env_output_entropy_conditions_on_actions_without_counting_action_choice(self) -> None:
        graph = nx.MultiDiGraph()
        _add_env_event(graph, "obs_a", "0", "act_a", "1", "obs_out_a", "4")
        _add_env_event(graph, "obs_b", "0", "act_b", "1", "obs_out_b", "4")
        _add_env_event(graph, "obs_c", "2", "act_c", "1", "obs_out_c", "5")

        unique_stats = env_output_entropy_unique_nodes(graph)
        pair_stats = env_output_entropy_obs_act_pairs(graph)

        self.assertGreater(unique_stats.weighted_entropy, 0.0)
        self.assertEqual(pair_stats.weighted_entropy, 0.0)
        self.assertEqual(unique_stats.source_nodes, 1)
        self.assertEqual(pair_stats.source_nodes, 2)

    def test_env_output_entropy_on_batch_is_zero_for_obs_act_pairs(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_obs_act_pair_patterns(graph)

        unique_stats = env_output_entropy_unique_nodes(graph)
        pair_stats = env_output_entropy_obs_act_pairs(graph)

        self.assertAlmostEqual(unique_stats.weighted_entropy, 1.6560350819218843)
        self.assertEqual(unique_stats.source_nodes, 4)
        self.assertEqual(unique_stats.total_weight, 400.0)
        self.assertEqual(pair_stats.weighted_entropy, 0.0)
        self.assertEqual(pair_stats.source_nodes, 37)
        self.assertEqual(pair_stats.total_weight, 399.0)

    def test_follow_stats_path_returns_pattern_entity_action_ag_links(self) -> None:
        graph, _join_stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)

        matches = follow_stats_path(graph, "Ep:obs:3")

        self.assertTrue(matches)
        self.assertTrue(all(graph.nodes[match["ea"]]["type"] == "$Ea" for match in matches))
        self.assertTrue(all(graph.nodes[match["entity"]]["type"] == "obs" for match in matches))
        self.assertTrue(all(graph.nodes[match["action"]]["type"] == "act" for match in matches))
        self.assertTrue(all(graph.nodes[match["ag"]]["type"] == "AG" for match in matches))

    def test_ranked_state_paths_from_zero_to_eight_are_sorted(self) -> None:
        graph, _stats = join_batch_runs(BATCH_DIR)

        paths = ranked_state_paths(graph, start_obs="0", target_obs="8")

        self.assertTrue(paths)
        self.assertEqual(paths, sorted(paths, key=lambda item: (item.memory_edges, item.pattern_size, item.action_graph_edges, item.ag_id, item.source, item.target)))
        for path in paths:
            self.assertEqual(path.obs_path[0], "0")
            self.assertEqual(path.obs_path[-1], "8")
            self.assertTrue(all(graph.nodes[node].get("ag_id") == path.ag_id for node in path.memory_path))

    def test_ranked_state_paths_ignore_transferred_pattern_edges(self) -> None:
        graph, _stats = join_batch_runs(BATCH_DIR)
        glue_one_node_patterns(graph)
        transfer_memory_edges_to_patterns(graph)

        paths = ranked_state_paths(graph, start_obs="0", target_obs="8")

        self.assertTrue(paths)
        self.assertTrue(all(not graph.nodes[node].get("is_pattern") for path in paths for node in path.memory_path))

    def test_state_path_table_contains_rank_and_scores(self) -> None:
        graph, _stats = join_batch_runs(BATCH_DIR)

        table = state_path_table(ranked_state_paths(graph, start_obs="0", target_obs="8"))

        self.assertEqual(table[0]["rank"], 1)
        self.assertIn("memory_edges", table[0])
        self.assertIn("pattern_size", table[0])
        self.assertIn("obs_path", table[0])
        self.assertIn("actions", table[0])


def _pattern_edge_data(graph, source: str, target: str, role: str) -> dict:
    for _, edge_target, data in graph.out_edges(source, data=True):
        if edge_target == target and data.get("type") == "N" and data.get("role") == role:
            return data
    raise AssertionError(f"missing pattern edge {source} -> {target} role={role}")


def _add_env_event(
    graph: nx.MultiDiGraph,
    prev_obs: str,
    prev_obs_label: str,
    act: str,
    act_label: str,
    next_obs: str,
    next_obs_label: str,
    *,
    rew_label: str = "0.0",
    done_label: str = "False",
) -> None:
    rew = f"rew_{act}"
    done = f"done_{act}"
    graph.add_node(prev_obs, label=prev_obs_label, type="obs")
    graph.add_node(act, label=act_label, type="act")
    graph.add_node(next_obs, label=next_obs_label, type="obs")
    graph.add_node(rew, label=rew_label, type="rew")
    graph.add_node(done, label=done_label, type="done")
    graph.add_edge(prev_obs, act, type="N", role="next_action")
    graph.add_edge(act, next_obs, type="N", role="act_obs")
    graph.add_edge(next_obs, rew, type="N", role="obs_rew")
    graph.add_edge(rew, done, type="N", role="rew_done")


if __name__ == "__main__":
    unittest.main()
