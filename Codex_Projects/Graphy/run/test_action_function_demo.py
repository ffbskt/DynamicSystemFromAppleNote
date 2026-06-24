from __future__ import annotations

import unittest

from action_function_demo import (
    DUMMY_FUNCTION,
    add_pointer,
    apply_done_effects,
    build_action_function,
    build_action_graph,
    build_control_triangle,
    build_done_function,
    build_env_function,
    build_function,
    build_runtime,
    commit_action_output,
    commit_env_output,
    input_output_ea_pair,
    last_output_node,
    memory_nodes,
    move_control_pointer,
    pointer_target,
    run_graph_function,
    run_one_step,
)
from model import Model


class ActionFunctionDemoTests(unittest.TestCase):
    def test_action_graph_has_deterministic_sequence_weights(self) -> None:
        model = Model()
        action_graph = build_action_graph(model)
        start = int(action_graph["start"])
        action_nodes: dict[int, int] = action_graph["actions"]  # type: ignore[assignment]

        start_weights = {
            int(model.G_base.nodes[target]["label"]): data["weight"]
            for _, target, data in model.G_base.out_edges(start, data=True)
            if data["type"] == "A"
        }
        self.assertEqual(start_weights, {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0})

        next_actions = {
            int(model.G_base.nodes[source]["label"]): int(model.G_base.nodes[target]["label"])
            for source in action_nodes.values()
            for _, target, data in model.G_base.out_edges(source, data=True)
            if data["type"] == "NEXT_ACTION"
        }
        self.assertEqual(next_actions, {0: 1, 1: 2, 2: 3, 3: 0})

    def test_control_triangle_pointer_moves_between_functions(self) -> None:
        model = Model()
        action_function = build_function(model, "dummy_action", DUMMY_FUNCTION.replace("dummy_call", "dummy_action"))
        env_function = build_function(model, "dummy_env", DUMMY_FUNCTION.replace("dummy_call", "dummy_env"))
        done_function = build_function(model, "dummy_done", DUMMY_FUNCTION.replace("dummy_call", "dummy_done"))
        control_pointer = build_control_triangle(model, action_function, env_function, done_function)

        self.assertEqual(pointer_target(model, control_pointer), action_function)
        self.assertEqual(move_control_pointer(model, control_pointer), env_function)
        self.assertEqual(move_control_pointer(model, control_pointer), done_function)
        self.assertEqual(move_control_pointer(model, control_pointer), action_function)

    def test_apply_function_links_input_ea_output_ea_and_function(self) -> None:
        model = Model()
        node = model.add_node("x", "node")
        function = build_function(model, "dummy_call", DUMMY_FUNCTION)

        input_ea = run_graph_function(model, function, [node, function])
        input_ea, output_ea = input_output_ea_pair(model, input_ea)

        self.assertEqual(model.G_base.nodes[input_ea]["type"], "$Ea")
        self.assertEqual(model.G_base.nodes[output_ea]["type"], "$Ea")
        self.assertTrue(model.G_base.has_edge(function, output_ea))
        self.assertEqual(model.G_base.edges[function, output_ea]["type"], "O")
        self.assertTrue(model.G_base.has_edge(input_ea, output_ea))
        self.assertEqual(model.G_base.edges[input_ea, output_ea]["type"], "F")

    def test_action_function_uses_action_pointer_and_commit_moves_pointer(self) -> None:
        model = Model()
        action_graph = build_action_graph(model)
        action_function = build_action_function(model)
        action_pointer = add_pointer(model, "ACTION_PTR", "action", int(action_graph["start"]), [action_function])

        run_graph_function(model, action_function, [*action_graph["nodes"], action_pointer])  # type: ignore[list-item]
        action_node = commit_action_output(model, action_function, action_pointer, action_graph)

        self.assertEqual(model.G_base.nodes[action_node]["label"], "0")
        self.assertEqual(model.G_base.nodes[pointer_target(model, action_pointer)]["label"], "0")

        run_graph_function(model, action_function, [*action_graph["nodes"], action_pointer, *memory_nodes(model)])  # type: ignore[list-item]
        action_node = commit_action_output(model, action_function, action_pointer, action_graph)

        self.assertEqual(model.G_base.nodes[action_node]["label"], "1")
        self.assertEqual(model.G_base.nodes[pointer_target(model, action_pointer)]["label"], "1")

    def test_env_function_returns_memory_subgraph_and_commit_links_it(self) -> None:
        runtime = build_runtime()
        model: Model = runtime["model"]  # type: ignore[assignment]
        action_graph = runtime["action_graph"]  # type: ignore[assignment]
        action_function = int(runtime["action_function"])
        env_function = int(runtime["env_function"])
        action_pointer = int(runtime["action_pointer"])
        memory_pointer = int(runtime["memory_pointer"])
        old_memory_end = pointer_target(model, memory_pointer)

        run_graph_function(model, action_function, [*action_graph["nodes"], action_pointer])  # type: ignore[index]
        action_node = commit_action_output(model, action_function, action_pointer, action_graph)  # type: ignore[arg-type]
        run_graph_function(model, env_function, [action_node, *memory_nodes(model), memory_pointer])
        output_nodes = commit_env_output(model, env_function, memory_pointer)

        by_type = {model.G_base.nodes[node]["type"]: node for node in output_nodes}
        self.assertEqual(model.G_base.nodes[by_type["act"]]["label"], "0")
        self.assertEqual(model.G_base.nodes[by_type["obs"]]["label"], "0")
        self.assertEqual(model.G_base.nodes[by_type["rew"]]["label"], "0.0")
        self.assertEqual(model.G_base.nodes[by_type["done"]]["label"], "False")
        self.assertTrue(model.G_base.has_edge(old_memory_end, by_type["act"]))
        self.assertEqual(model.G_base.edges[old_memory_end, by_type["act"]]["type"], "MEM_NEXT")

    def test_done_function_moves_memory_pointer_and_resets_action_on_done(self) -> None:
        runtime = build_runtime()
        model: Model = runtime["model"]  # type: ignore[assignment]
        action_graph = runtime["action_graph"]  # type: ignore[assignment]
        done_function = int(runtime["done_function"])
        memory_pointer = int(runtime["memory_pointer"])
        action_pointer = int(runtime["action_pointer"])

        action_node = model.add_node(2, "act", step=0)
        obs_node = model.add_node(7, "obs", step=0)
        rew_node = model.add_node(0.0, "rew", step=0)
        done_node = model.add_node(True, "done", step=0)
        model.add_edge(action_node, obs_node, type="M")
        model.add_edge(obs_node, rew_node, type="M")
        model.add_edge(rew_node, done_node, type="M")
        move_target = action_graph["actions"][2]  # type: ignore[index]
        from action_function_demo import move_pointer

        move_pointer(model, action_pointer, move_target)
        run_graph_function(model, done_function, [*memory_nodes(model), memory_pointer])
        apply_done_effects(model, done_function, memory_pointer, action_pointer, int(action_graph["start"]))  # type: ignore[arg-type]

        self.assertEqual(pointer_target(model, memory_pointer), done_node)
        self.assertEqual(pointer_target(model, action_pointer), int(action_graph["start"]))

    def test_full_loop_adds_memory_and_moves_three_pointers(self) -> None:
        runtime = build_runtime()
        model: Model = runtime["model"]  # type: ignore[assignment]
        control_pointer = int(runtime["control_pointer"])
        action_function = int(runtime["action_function"])
        env_function = int(runtime["env_function"])
        done_function = int(runtime["done_function"])
        memory_pointer = int(runtime["memory_pointer"])
        action_pointer = int(runtime["action_pointer"])

        first = run_one_step(runtime)
        move_control_pointer(model, control_pointer)
        move_control_pointer(model, control_pointer)
        move_control_pointer(model, control_pointer)
        second = run_one_step(runtime)

        self.assertEqual(first["action"], "0")
        self.assertEqual(second["action"], "1")
        self.assertEqual(pointer_target(model, control_pointer), action_function)
        self.assertIn(pointer_target(model, memory_pointer), memory_nodes(model))
        self.assertEqual(model.G_base.nodes[pointer_target(model, action_pointer)]["label"], "1")
        self.assertTrue(any(data.get("type") == "O" for _, _, data in model.G_base.out_edges(action_function, data=True)))
        self.assertTrue(any(data.get("type") == "O" for _, _, data in model.G_base.out_edges(env_function, data=True)))
        self.assertTrue(any(data.get("type") == "O" for _, _, data in model.G_base.out_edges(done_function, data=True)))


if __name__ == "__main__":
    unittest.main()
