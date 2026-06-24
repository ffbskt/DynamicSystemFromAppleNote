from __future__ import annotations

import unittest

from frozen_lake_ollama.rule_program import (
    chosen_action_from_trace,
    load_rule_context,
    parse_final_decision,
    parse_rule_line,
    split_rule_blocks,
)


class RuleProgramTests(unittest.TestCase):
    def test_load_validate_and_split_minimal_rules(self) -> None:
        blocks = split_rule_blocks(load_rule_context())
        self.assertEqual([block["id"] for block in blocks], ["R1", "R2", "R3", "R4", "R5"])

    def test_parse_rule_line_checks_rule_id_and_status(self) -> None:
        line, error = parse_rule_line('{"line":"R2 DONE A 3 UNKNOWN"}', "R2")
        self.assertIsNone(error)
        self.assertEqual(line, "R2 DONE A 3 UNKNOWN")

        line, error = parse_rule_line('{"line":"R3 MAYBE PICK 3"}', "R3")
        self.assertIsNone(line)
        self.assertIn("status", error)

    def test_parse_final_decision_and_trace_choice(self) -> None:
        final, error = parse_final_decision('{"trace":["R5 DONE CHOOSE 2"],"action":2}')
        self.assertIsNone(error)
        self.assertEqual(final["action"], 2)
        self.assertEqual(chosen_action_from_trace(final["trace"]), 2)


if __name__ == "__main__":
    unittest.main()
