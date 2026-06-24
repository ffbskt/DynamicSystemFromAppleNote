from __future__ import annotations

import unittest

from steppy_graph_agent.parser import ParseError, parse_env_action, parse_memory_command, parse_memory_patch


class ParserTest(unittest.TestCase):
    def test_parse_env_action(self) -> None:
        parsed = parse_env_action('{"action_type":"env_action","action":2,"reason":"try"}', [0, 1, 2, 3])
        self.assertEqual(parsed["action"], 2)

    def test_reject_illegal_env_action(self) -> None:
        with self.assertRaises(ParseError):
            parse_env_action('{"action_type":"env_action","action":9}', [0, 1, 2, 3])

    def test_parse_memory_command(self) -> None:
        parsed = parse_memory_command(
            '{"action_type":"memory_action","operation":"compress","target_selector":{"type":"nodes","node_ids":["1"]}}'
        )
        self.assertEqual(parsed["operation"], "compress")

    def test_parse_memory_patch_defaults(self) -> None:
        patch = parse_memory_patch('{"memory_patch":{"create_nodes":[{"body":"rule"}]}}')
        self.assertEqual(len(patch["create_nodes"]), 1)
        self.assertEqual(patch["create_edges"], [])
        self.assertEqual(patch["deprecate_nodes"], [])


if __name__ == "__main__":
    unittest.main()

