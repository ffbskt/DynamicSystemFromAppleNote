# Run_8: Graph-Executed Memory/RL Agent

This run splits the proposed system into small modules with tests. The graph keeps function nodes, agent actions, observations, rewards, memory versions, prompts, evaluations, and energy state in one Run_6-style JSON object.

Run tests with the project virtualenv:

```bash
/Users/mushroom/Documents/Codex/Projects/Steppy/.venv/bin/python -m unittest discover -s /Users/mushroom/Documents/Codex/Projects/Steppy/Runers/Run_8/tests
```

For real FrozenLake/Ollama runs, use the neighboring LLM2 virtualenv because it matches the older Run_7 dependency setup:

```bash
/Users/mushroom/Documents/Codex/Projects/LLM2/.venv/bin/python /Users/mushroom/Documents/Codex/Projects/Steppy/Runers/Run_8/frozen_lake_ollama_run.py --max-env-steps 10 --target-wins 1
```

The runner uses Run_7-compatible defaults: `gemma4:e2b`, `http://127.0.0.1:11434/api/chat`, `FrozenLake-v1`, non-slippery by default, analyst/action two-call prompting, and the same seeds/temperatures.
