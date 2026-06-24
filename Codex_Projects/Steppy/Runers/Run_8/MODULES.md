# Run_8 Modules And Tests

`graph_storage.py`
Stores Run_6-style graph JSON with `nodes_collection` and `edges_collection`. It adds nodes, edges, version links, visibility filtering, save/load.
Tests: add/find edges, versioning, visibility, save/load.

`execution_engine.py`
Walks `control_next` edges, executes function nodes from the registry, and stores each function output as a graph node.
Tests: runs a stub function chain and stores output nodes.

`agent_registry.py`
Maps graph function names like `env_step` or `rl_action_agent` to Python callables and keeps visibility metadata.
Tests: registered functions resolve, unknown functions fail clearly.

`prompt_builder.py`
Builds strict JSON-schema prompts for upper planner, RL action, RL evaluator, memory action, memory edit, and memory evaluator.
Tests: prompt includes energy/state and expected action schema.

`parser.py`
Parses LLM JSON for environment actions, memory commands, and memory patches.
Tests: accepts valid action/command/patch, rejects illegal actions.

`verifier.py`
Checks legal environment actions, energy availability, memory command targets, and protected memory patch targets.
Tests: rejects zero-energy action, illegal action, and protected-node deprecation.

`env_adapter.py`
Wraps Gym-like environments and normalizes `reset`/`step` outputs. Includes `CounterEnv` for offline tests.
Tests: legal actions, reset, step, reward/done normalization.

`memory_manager.py`
Reads last steps, computes active memory text, applies memory patches, creates memory nodes, and deprecates old nodes.
Tests: last-step sorting, patch create/deprecate behavior.

`retriever.py`
Retrieves recent steps, active memory sorted by score, and visibility-filtered graph views.
Tests: recent step retrieval and high-score active memory ordering.

`energy_manager.py`
Updates global energy and memory size. Env and memory actions cost 1 energy; memory overflow above 50 costs 1 extra.
Tests: action cost, reward recovery, overflow penalty.

`evaluator_manager.py`
Stores local evaluator scores/messages linked to the action they evaluate. These scores do not update global energy.
Tests: evaluation node and `evaluated` edge creation.

`scheduler.py`
Chooses `env_action_path`, `memory_action_path`, or `stop` from energy, memory size, reward, and local score.
Tests: zero energy stops, memory overflow chooses memory path, normal state chooses env path.

`ollama_client.py`
Thin HTTP wrapper around local Ollama chat. It is intentionally not called by unit tests.

`default_graph.py`
Builds the first executable graph: `$S -> observe -> planner -> prompt -> action -> parse -> verify -> env -> evaluate -> store -> energy -> $S`.

`run_graph.py`
Executable demo. It imports the modules, builds the graph, registers function implementations, runs one deterministic step with `CounterEnv`, and saves `runs/demo_graph.json`.

