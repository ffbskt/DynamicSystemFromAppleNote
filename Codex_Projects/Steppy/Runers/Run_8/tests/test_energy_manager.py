from __future__ import annotations

import unittest

from steppy_graph_agent.energy_manager import EnergyManager, EnergyState


class EnergyManagerTest(unittest.TestCase):
    def test_action_costs_energy(self) -> None:
        manager = EnergyManager()
        next_state = manager.update(EnergyState(energy=100), action_kind="env_action")
        self.assertEqual(next_state.energy, 99)
        self.assertEqual(next_state.step, 1)

    def test_reward_recovers_energy(self) -> None:
        manager = EnergyManager()
        next_state = manager.update(EnergyState(energy=50), action_kind="env_action", env_reward=3)
        self.assertEqual(next_state.energy, 52)

    def test_memory_overflow_adds_cost(self) -> None:
        manager = EnergyManager(memory_unit_letters=1, memory_limit=3)
        next_state = manager.update(EnergyState(energy=10), action_kind="memory_action", active_memory_text="abcd")
        self.assertEqual(next_state.energy, 8)
        self.assertEqual(next_state.memory_size, 4)


if __name__ == "__main__":
    unittest.main()

