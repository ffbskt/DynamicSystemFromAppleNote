from __future__ import annotations

import unittest

from frozen_lake_ollama.validator import validate_action_response


class ValidatorTests(unittest.TestCase):
    def test_accepts_valid_action_json(self) -> None:
        parsed, error = validate_action_response(
            '{"reasons_of_action": ["try"], "action": 2}'
        )
        self.assertIsNone(error)
        self.assertEqual(parsed["action"], 2)

    def test_rejects_missing_schema_keys(self) -> None:
        parsed, error = validate_action_response('{"action": 2}')
        self.assertIsNone(parsed)
        self.assertIn("missing keys", error)
        self.assertNotIn("important_memory_fragments", error)

    def test_rejects_illegal_action(self) -> None:
        parsed, error = validate_action_response(
            '{"reasons_of_action": [], "action": 8}'
        )
        self.assertIsNone(parsed)
        self.assertIn("illegal", error)


if __name__ == "__main__":
    unittest.main()
