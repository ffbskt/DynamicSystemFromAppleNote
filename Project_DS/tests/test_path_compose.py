from __future__ import annotations

import random
import unittest

from project_ds import (
    MemoryGraph,
    build_route_to_goal,
    build_route_via_composition,
    collect_triples,
    compose_paths,
    extract_triples,
    find_path,
    generate_x_loop_graph,
    insert_actions,
    path_to_action_graph,
    run_action_graph,
    transitions_to_triples,
    verify_route,
)


def _build_memory(events: list[tuple[str, str]]) -> MemoryGraph:
    """Build a deterministic memory from (act, obs) pairs."""
    m = MemoryGraph()
    for act, obs in events:
        m.add_node(act, "act")
        m.add_node(obs, "obs")
        m.add_node("0.0", "rew")
        m.add_node("False", "done")
    return m


class ExtractTriplesTest(unittest.TestCase):
    def test_first_prev_obs_defaults_to_zero(self) -> None:
        m = _build_memory([("1", "4"), ("2", "5")])
        triples = extract_triples(m, trajectory_index=0)
        self.assertEqual(len(triples), 2)
        self.assertEqual(triples[0]["from_obs"], "0")
        self.assertEqual(triples[0]["act"], "1")
        self.assertEqual(triples[0]["to_obs"], "4")
        self.assertEqual(triples[1]["from_obs"], "4")
        self.assertEqual(triples[0]["source"], ("memory", 0, 0))


class FindPathTest(unittest.TestCase):
    def test_finds_direct_two_step_path(self) -> None:
        triples = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
            {"from_obs": "4", "act": "2", "to_obs": "5", "source": ("memory", 0, 1)},
        ]
        path = find_path(triples, "0", "5")
        self.assertIsNotNone(path)
        self.assertEqual(path["obs_seq"], ["0", "4", "5"])
        self.assertEqual(path["acts"], ["1", "2"])

    def test_returns_none_when_no_route(self) -> None:
        triples = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
        ]
        self.assertIsNone(find_path(triples, "0", "9"))

    def test_zero_length_path_when_start_equals_end(self) -> None:
        path = find_path([], "0", "0")
        self.assertEqual(path["obs_seq"], ["0"])
        self.assertEqual(path["acts"], [])

    def test_prefers_shorter_route_under_bfs(self) -> None:
        triples = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
            {"from_obs": "4", "act": "2", "to_obs": "5", "source": ("memory", 0, 1)},
            {"from_obs": "0", "act": "2", "to_obs": "1", "source": ("memory", 1, 0)},
            {"from_obs": "1", "act": "1", "to_obs": "5", "source": ("memory", 1, 1)},
        ]
        path = find_path(triples, "0", "5")
        self.assertEqual(len(path["acts"]), 2)


class ComposePathsTest(unittest.TestCase):
    def test_concatenates_at_join_obs_and_preserves_evidence(self) -> None:
        triples_a = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
        ]
        triples_b = [
            {"from_obs": "4", "act": "2", "to_obs": "5", "source": ("memory", 1, 3)},
        ]
        left = find_path(triples_a, "0", "4")
        right = find_path(triples_b, "4", "5")
        composed = compose_paths(left, right)

        self.assertEqual(composed["obs_seq"], ["0", "4", "5"])
        self.assertEqual(composed["acts"], ["1", "2"])
        self.assertEqual(composed["evidence"]["composition"], "concat")
        self.assertEqual(composed["evidence"]["join_obs"], "4")
        self.assertEqual(composed["steps"][0]["source"], ("memory", 0, 0))
        self.assertEqual(composed["steps"][1]["source"], ("memory", 1, 3))

    def test_rejects_mismatched_join(self) -> None:
        triples_a = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
        ]
        triples_b = [
            {"from_obs": "9", "act": "2", "to_obs": "5", "source": ("memory", 1, 0)},
        ]
        left = find_path(triples_a, "0", "4")
        right = find_path(triples_b, "9", "5")
        with self.assertRaises(ValueError):
            compose_paths(left, right)


class TransitionsToTriplesTest(unittest.TestCase):
    def test_only_transition_kind_is_used(self) -> None:
        objects = [
            {"kind": "transition", "obs_in": "0", "act": "1", "obs_out": "4"},
            {"kind": "forbidden_obs", "label": "4"},
            {"kind": "transition", "obs_in": "4", "act": "2", "obs_out": "5"},
        ]
        triples = transitions_to_triples(objects)
        self.assertEqual(len(triples), 2)
        self.assertEqual(triples[0]["source"], ("object", 0))
        self.assertEqual(triples[1]["source"], ("object", 2))


class BuildRouteToGoalTest(unittest.TestCase):
    def test_uses_memory_when_direct_path_exists(self) -> None:
        memories = [_build_memory([("1", "4"), ("2", "5")])]
        result = build_route_to_goal(memories, start_obs="0", goal_obs="5")
        self.assertEqual(result["reason"], "route_built")
        self.assertFalse(result["used_objects"])
        self.assertEqual(result["path"]["obs_seq"], ["0", "4", "5"])

    def test_falls_back_to_objects_when_memory_alone_cannot_bridge(self) -> None:
        memories = [_build_memory([("1", "4")])]
        objects = [
            {"kind": "transition", "obs_in": "4", "act": "2", "obs_out": "5"},
        ]
        result = build_route_to_goal(
            memories,
            start_obs="0",
            goal_obs="5",
            transition_objects=objects,
        )
        self.assertEqual(result["reason"], "route_built")
        self.assertTrue(result["used_objects"])
        sources = [step["source"] for step in result["path"]["steps"]]
        self.assertIn(("object", 0), sources)

    def test_reports_no_route_when_unreachable(self) -> None:
        memories = [_build_memory([("1", "4")])]
        result = build_route_to_goal(memories, start_obs="0", goal_obs="9")
        self.assertEqual(result["reason"], "no_route_found")
        self.assertIsNone(result["action_graph"])


class PathToActionGraphTest(unittest.TestCase):
    def test_round_trip_in_env_reproduces_obs_sequence(self) -> None:
        """A deterministic env path: 0 -1-> 4 -2-> 5 must replay exactly."""
        triples = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
            {"from_obs": "4", "act": "2", "to_obs": "5", "source": ("memory", 0, 1)},
        ]
        path = find_path(triples, "0", "5")
        action_graph = path_to_action_graph(path, rng=random.Random(0))

        memory_graph, _ = run_action_graph(action_graph, steps=len(action_graph.nodes))
        obs_seq = [n["label"] for n in memory_graph.nodes if n["type"] == "obs"]
        self.assertEqual(obs_seq, ["4", "5"])

    def test_verify_route_reports_match(self) -> None:
        triples = [
            {"from_obs": "0", "act": "1", "to_obs": "4", "source": ("memory", 0, 0)},
            {"from_obs": "4", "act": "2", "to_obs": "5", "source": ("memory", 0, 1)},
        ]
        path = find_path(triples, "0", "5")
        action_graph = path_to_action_graph(path)
        verification = verify_route(action_graph, expected_obs_seq=path["obs_seq"])
        self.assertEqual(verification["matched_prefix"], 2)
        self.assertTrue(verification["reached_goal"])


class BuildRouteViaCompositionTest(unittest.TestCase):
    def test_explicit_composition_preserves_two_halves(self) -> None:
        memories = [_build_memory([("1", "4"), ("2", "5")])]
        result = build_route_via_composition(
            memories,
            start_obs="0",
            waypoint_obs="4",
            goal_obs="5",
        )
        self.assertEqual(result["reason"], "composed")
        self.assertEqual(result["path"]["obs_seq"], ["0", "4", "5"])
        self.assertEqual(result["path"]["evidence"]["join_obs"], "4")


class EndToEndDeterministicEnvTest(unittest.TestCase):
    def test_generated_then_built_route_replays_in_env(self) -> None:
        """Generate trajectories, build a route to a reachable obs, run it,
        verify the actual obs sequence matches the predicted one."""
        rng = random.Random(11)
        memories = []
        for _ in range(8):
            x = generate_x_loop_graph(
                random.Random(rng.randrange(2**32)),
                w_continue=0.85,
                w_stop=0.15,
                max_steps=6,
            )
            ag = insert_actions(x, random.Random(rng.randrange(2**32)))
            mem, _ = run_action_graph(ag, steps=16)
            memories.append(mem)

        triples = collect_triples(memories)
        reachable = sorted({t["to_obs"] for t in triples} - {"0"})
        self.assertTrue(reachable, "expected at least one non-zero obs visited")
        target = reachable[0]

        result = build_route_to_goal(memories, start_obs="0", goal_obs=target)
        self.assertEqual(result["reason"], "route_built")
        verification = verify_route(
            result["action_graph"], expected_obs_seq=result["path"]["obs_seq"]
        )
        self.assertTrue(verification["reached_goal"])
        self.assertEqual(verification["actual_obs_seq"], result["path"]["obs_seq"][1:])


if __name__ == "__main__":
    unittest.main()
