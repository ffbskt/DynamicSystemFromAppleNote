from __future__ import annotations

import unittest

from frozen_lake_ollama.memory import EnergyState, EventMemory


class MemoryTests(unittest.TestCase):
    def test_event_has_requested_identity_and_fields(self) -> None:
        memory = EventMemory()
        event = memory.add_event(
            event_id="2026-05-14T12:00:00.000+04:00",
            game=2,
            step=3,
            act=1,
            obs=4,
            rew=0.0,
            novelty_rew=5,
            done=False,
            important_memory_fragments_len=1,
            reasons_of_action_len=2,
        )
        self.assertIsInstance(event["id"], str)
        self.assertIn("T", event["id"])
        self.assertEqual(event["n_game"], 2)
        self.assertEqual(event["n_step"], 3)
        self.assertEqual(event["act"], 1)
        self.assertEqual(event["obs"], 4)
        self.assertEqual(event["rew"], 0.0)
        self.assertEqual(event["novelty_rew"], 5)
        self.assertEqual(event["important_memory_fragments_len"], 1)
        self.assertEqual(event["reasons_of_action_len"], 2)
        self.assertFalse(event["done"])

    def test_saved_memory_is_plain_events_without_summary(self) -> None:
        memory = EventMemory()
        energy = EnergyState(total=9)
        memory.add_event(
            event_id="2026-05-14T12:00:00.000+04:00",
            game=1,
            step=0,
            act=2,
            obs=1,
            rew=0.0,
            novelty_rew=5,
            done=False,
            important_memory_fragments_len=0,
            reasons_of_action_len=1,
        )
        saved = memory.to_json(energy)
        self.assertEqual(sorted(saved), ["events", "novelty_rew", "open_states", "total_energy"])

    def test_last_events_limits_context(self) -> None:
        memory = EventMemory()
        memory.add_event(
            event_id="a",
            game=1,
            step=0,
            act=1,
            obs=4,
            rew=0,
            novelty_rew=5,
            done=False,
            important_memory_fragments_len=0,
            reasons_of_action_len=0,
        )
        memory.add_event(
            event_id="b",
            game=1,
            step=1,
            act=2,
            obs=5,
            rew=0,
            novelty_rew=5,
            done=True,
            important_memory_fragments_len=0,
            reasons_of_action_len=0,
        )
        self.assertEqual([item["id"] for item in memory.last_events(1)], ["b"])

    def test_count_novelty_updates_open_states_and_total(self) -> None:
        memory = EventMemory()
        self.assertEqual(memory.count_novelty(4, done=False), 5)
        self.assertEqual(memory.count_novelty(4, done=False), 0)
        self.assertEqual(memory.count_novelty(5, done=True), 5)
        self.assertEqual(memory.novelty_rew, 10)
        self.assertEqual(memory.open_states, {"4"})

    def test_validation_error_is_memory_event(self) -> None:
        memory = EventMemory()
        event = memory.add_validation_error(
            event_id="bad-json",
            game=1,
            step=0,
            error="missing action",
            validation_error_number=3,
            fine=8,
            energy_after=8,
        )
        self.assertEqual(event["id"], "bad-json")
        self.assertEqual(event["error"], "missing action")
        self.assertEqual(event["validation_error_number"], 3)
        self.assertEqual(event["fine"], 8)


class EnergyTests(unittest.TestCase):
    def test_energy_costs_and_reward_recovery(self) -> None:
        energy = EnergyState(total=5, reward_gain=10, max_total=12)
        energy.spend_action()
        self.assertEqual(energy.total, 4)
        energy.recover_novelty(5)
        self.assertEqual(energy.total, 9)
        energy.spend_invalid_json()
        self.assertEqual(energy.total, 7)
        energy.spend_invalid_json(1)
        self.assertEqual(energy.total, 6)
        energy.recover_reward(1.0)
        self.assertEqual(energy.total, 12)


if __name__ == "__main__":
    unittest.main()
