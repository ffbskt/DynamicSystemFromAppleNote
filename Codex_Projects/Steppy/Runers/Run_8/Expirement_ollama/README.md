# Explore 4 Actions Ollama Experiment

Goal: run a simpler local task before reward-solving FrozenLake.

Each attempt resets FrozenLake and gives the agent 4 steps. The local goal is:

- use all four actions `0,1,2,3`
- maximize different observations
- after the 4-step attempt, evaluator scores local progress
- memory agent compresses the trace into rules
- middle agent analyzes memory/prompt problems and proposes prompt edits for head/action agents

Run with the Run_7-compatible venv:

```bash
/Users/mushroom/Documents/Codex/Projects/LLM2/.venv/bin/python /Users/mushroom/Documents/Codex/Projects/Steppy/Runers/Run_8/Expirement_ollama/explore_4_actions.py --attempts 5 --steps-per-attempt 4
```

Structured-memory variant:

```bash
/Users/mushroom/Documents/Codex/Projects/LLM2/.venv/bin/python /Users/mushroom/Documents/Codex/Projects/Steppy/Runers/Run_8/Expirement_ollama/explore_8_structured_memory.py --games 2 --actions-per-game 8
```

This version adds a `structural_preserver` after the memory actor. If the memory patch is missing concrete sequence data, does not continue the previous memory version, or contradicts previous memory without evidence, the memory actor gets up to 3 rewrite attempts. A memory evaluator then chooses the best candidate patch.
