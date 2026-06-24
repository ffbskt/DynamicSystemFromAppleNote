from __future__ import annotations

import random
import unittest

from project_ds import (
    MemoryGraph,
    evaluate_object,
    match_object,
    random_object,
    rank_objects,
)


def _build_memory(events: list[tuple[str, str]]) -> MemoryGraph:
    """Helper: build a MemoryGraph from a list of (act_label, obs_label) pairs."""
    m = MemoryGraph()
    for act_label, obs_label in events:
        m.add_node(act_label, "act")
        m.add_node(obs_label, "obs")
        m.add_node("0.0", "rew")
        m.add_node("False", "done")
    return m


class TransitionMatcherTest(unittest.TestCase):
    def test_counts_exact_triples(self) -> None:
        """Memory: 0 -1-> 1 -2-> 2 -1-> 1; object (1, 2, 2) fires once."""
        m = _build_memory([("1", "1"), ("2", "2"), ("1", "1")])
        result = match_object({"kind": "transition", "obs_in": "1", "act": "2", "obs_out": "2"}, m)
        self.assertEqual(result["witnesses"], 1)
        self.assertEqual(result["preconditions"], 1)
        self.assertEqual(result["correct"], 1)

    def test_records_wrong_next_obs(self) -> None:
        """If precondition matches but next obs differs, witnesses=0 but preconditions=1."""
        m = _build_memory([("1", "1"), ("2", "5"), ("1", "1")])
        result = match_object({"kind": "transition", "obs_in": "1", "act": "2", "obs_out": "2"}, m)
        self.assertEqual(result["witnesses"], 0)
        self.assertEqual(result["preconditions"], 1)
        self.assertEqual(result["correct"], 0)


class ForbiddenObsMatcherTest(unittest.TestCase):
    def test_fires_when_label_absent(self) -> None:
        m = _build_memory([("1", "1"), ("2", "2")])
        result = match_object({"kind": "forbidden_obs", "label": "9"}, m)
        self.assertEqual(result["witnesses"], 1)
        self.assertEqual(result["forbidden_count"], 0)

    def test_does_not_fire_when_label_present(self) -> None:
        m = _build_memory([("1", "1"), ("2", "9")])
        result = match_object({"kind": "forbidden_obs", "label": "9"}, m)
        self.assertEqual(result["witnesses"], 0)
        self.assertEqual(result["forbidden_count"], 1)


class MinRevisitsMatcherTest(unittest.TestCase):
    def test_fires_when_enough_labels_revisited(self) -> None:
        """obs labels: 1,2,1,2 -> 2 labels revisited; min=2 fires."""
        m = _build_memory([("1", "1"), ("2", "2"), ("1", "1"), ("2", "2")])
        result = match_object({"kind": "min_revisits", "min": 2}, m)
        self.assertEqual(result["witnesses"], 1)
        self.assertEqual(result["revisited_labels"], 2)

    def test_does_not_fire_when_below_threshold(self) -> None:
        m = _build_memory([("1", "1"), ("2", "2")])
        result = match_object({"kind": "min_revisits", "min": 1}, m)
        self.assertEqual(result["witnesses"], 0)
        self.assertEqual(result["revisited_labels"], 0)


class EvaluateAndRankTest(unittest.TestCase):
    def test_evaluate_aggregates_across_trajectories(self) -> None:
        trajectories = [
            _build_memory([("1", "1"), ("2", "2")]),
            _build_memory([("1", "1"), ("2", "2"), ("1", "1"), ("2", "2")]),
        ]
        obj = {"kind": "transition", "obs_in": "1", "act": "2", "obs_out": "2"}
        report = evaluate_object(obj, trajectories)

        self.assertEqual(report["support"], 3)
        self.assertEqual(report["trajectories_matched"], 2)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["size"], 1.5)
        self.assertEqual(report["entropy"], 0.0)

    def test_rank_orders_low_entropy_high_support_first(self) -> None:
        confident_high = {"object": {"kind": "transition"}, "entropy": 0.0, "support": 10}
        confident_low = {"object": {"kind": "transition"}, "entropy": 0.0, "support": 3}
        uncertain = {"object": {"kind": "transition"}, "entropy": 0.9, "support": 20}
        no_entropy = {"object": {"kind": "forbidden_obs"}, "entropy": None, "support": 4}
        ranked = rank_objects([uncertain, no_entropy, confident_low, confident_high])
        self.assertEqual(ranked[0], confident_high)
        self.assertEqual(ranked[1], confident_low)


class RandomObjectFactoryTest(unittest.TestCase):
    def test_draws_params_from_pool_and_is_reproducible(self) -> None:
        memories = [
            _build_memory([("1", "1"), ("2", "2"), ("3", "5")]),
            _build_memory([("0", "0"), ("1", "1")]),
        ]
        rng1 = random.Random(7)
        rng2 = random.Random(7)
        objects1 = [random_object(rng1, memories) for _ in range(8)]
        objects2 = [random_object(rng2, memories) for _ in range(8)]
        self.assertEqual(objects1, objects2)
        for obj in objects1:
            self.assertIn(obj["kind"], {"transition", "forbidden_obs", "min_revisits"})
            if obj["kind"] == "transition":
                self.assertIn(obj["obs_in"], {"0", "1", "2", "5"})
                self.assertIn(obj["obs_out"], {"0", "1", "2", "5"})
                self.assertIn(obj["act"], {"0", "1", "2", "3"})
            if obj["kind"] == "forbidden_obs":
                self.assertIn(obj["label"], {"0", "1", "2", "5"})
            if obj["kind"] == "min_revisits":
                self.assertIn(obj["min"], {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
