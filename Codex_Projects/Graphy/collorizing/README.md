# run_2_act_mem

Small action-memory graph experiment.

The file [run.py](/Users/mushroom/Documents/Codex/Projects/Graphy/run_2_act_mem/run.py) keeps the runtime simple:

```text
ActionGraph  -> generates action nodes
MemoryGraph  -> stores act -N-> obs and obs -N-> rew / done
```

Core functions:

```text
get_next_action(ActionGraph, pointer=None)
add_next_action(MemoryGraph, action_node)
env_step(MemoryGraph) -> small env output subgraph
add_next_event(MemoryGraph, env_output)
```

Reset after terminal state is handled inside `env_step`, because that is where
the environment transition is computed. If the previous event ended the game,
the next action is applied from start observation `0`.

