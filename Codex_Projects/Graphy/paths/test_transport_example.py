from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from paths.Transport import apply_transport, build_action_pattern_graph, build_loop_transfer_structure
from paths.policys import all_edges_policy, deterministic_all_policy
from vis import visualize_glued_graph


class TransportExampleTest(unittest.TestCase):
    def test_first_picture_example_and_write_pngs(self) -> None:
        init_graph = build_action_pattern_graph()
        transfer_graph = build_loop_transfer_structure()
        run = apply_transport(init_graph, transfer_graph, deterministic_all_policy(), all_edges_policy())

        out_dir = PROJECT_DIR / "paths" / "png"
        visualize_glued_graph(run.init_graph, out_dir / "transport_example_1_init.png", title="transport init pattern")
        visualize_glued_graph(run.transfer_graph, out_dir / "transport_example_2_transfer.png", title="transport structure")
        visualize_glued_graph(run.binding_graph, out_dir / "transport_example_3_binding.png", title="transport binding")
        visualize_glued_graph(run.result_graph, out_dir / "transport_example_4_result.png", title="transport generated result")

        self.assertEqual(run.bindings["$X"], ["a1", "a2", "a3", "a4"])
        self.assertEqual(sum(1 for _, data in run.result_graph.nodes(data=True) if data.get("type") == "En"), 16)


if __name__ == "__main__":
    unittest.main()
