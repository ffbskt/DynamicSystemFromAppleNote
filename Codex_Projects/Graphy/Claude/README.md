# Graphy / Claude — Object Generator and Learning Agent

## Core idea

The environment takes an action and returns `(obs, reward, done)`.
An agent that knows only its own actions cannot predict which obs comes next:

```
H(obs | action) ≈ 1.66 bits   — high uncertainty
H(obs | obs_prev, action) = 0  — fully determined
```

The goal is to **automatically discover the minimal subgraph pattern**
(called an *object*) that reduces env-output entropy to zero, and then
use that object to build a better policy.

---

## What is an object?

An object is a **subgraph pattern** that:
- appears many times in memory (high *support*)
- when known, leaves no uncertainty in the env output (low *entropy*)
- is as small as possible (good *compression*)

```
act:$X alone           → H = 1.66  (poor object, uncertain)
obs:$X + act:$X        → H = 0.0   (good object, fully predictive)
```

The score balances all three:

```
score = support / (sqrt(size) × (1 + H))
```

---

## Files

```
object_generator.py   automatic object discovery via beam search
agent.py              learning agent with memory, shadow pointers, policy editing
test_agents.py        multi-agent test suite (all pass)
README.md             this file
```

---

## object_generator.py

### Algorithm

```
seed:   act:$X   (universal action — worst object, baseline entropy)

specialize:
  1. label-constrain any wildcard node  → act:0 / act:1 / obs:3 / ...
  2. extend: add predecessor obs node   → obs:$X -N(next_action)-> act:$X

score each candidate:
  match_pattern(graph, pattern)      → list of matches
  env_entropy(graph, pattern, matches) → weighted conditional H
  score = support / sqrt(size) / (1 + H)

beam: keep top-K patterns with H > 0 for next level
stop: H = 0 reached — no further specialization needed
```

### Entropy computation (correct conditional form)

Entropy is grouped by the **concrete binding** of each match, then weighted-averaged.
This is critical: pooling all matches would give wrong results for wildcard patterns.

```
For each match → context_key = "act:0|obs:3"
For each unique context_key → H(env_outputs)
Return: weighted average H across all context keys
```

Result on the 20-run batch fixture:

```
rank 1   obs:$X + act:$X   support=380   H=0.0   score=219
rank 2   act:$X            support=400   H=1.66  score=151
```

Any obs + any action already determines the output in this env —
so the wildcard pair is the smallest, highest-support zero-entropy object.

---

## agent.py

### Architecture

```
AgentMemory    own nx.MultiDiGraph
               schema: obs -next_action-> act -act_obs-> obs -obs_rew-> rew -rew_done-> done
               inter-episode edges carry inter_run=True so object_generator skips them

PolicyGraph    action graph with T-link specializations
               N-edges: weighted next-action walk
               T-edges: obs-conditional branches (nothing removed — transformation rule)

ShadowPointer  read_shadow(memory, obs_label)
               finds all memory nodes matching current obs label
               shows: how many times this state was seen,
                      which actions were tried,
                      which next states resulted,
                      average immediate reward per action
```

### Rewards

| Signal | When | How much |
|---|---|---|
| `r_env` | env returns reward (reach obs:15) | 1.0 |
| `r_first` | new obs label seen for first time | 0.5 |
| `r_path` | shortest path between random obs pair shrinks | 1.0 / path_len |
| `r_comp` | new zero-entropy objects found (gain over prev best) | score × 0.1 |
| `r_fine` | memory nodes exceed 300 | -0.01 per excess node |

### Agent step

```
1. effective_obs = 0 if previous_done else current_obs
2. shadow = read_shadow(memory, effective_obs)     # history of this state
3. action = policy.select_action(effective_obs)    # T-link resolution + weighted walk
4. next_obs, rew, done = grid_step(effective_obs, action)
5. memory.record_action(action)                    # marks inter-episode edges
6. memory.record_event(next_obs, rew, done)
7. compute rewards
8. every 10 steps: _edit_policy()
```

### Policy editing (transformation rule)

From `transformation.py`: **nothing is removed, only T-links are added**.

```
parent_action_node -T(obs_condition=X)-> parent_action_node:obs:X
```

The specialized node inherits the parent's N-links with an optional
boost toward the action that shadow pointers suggest is best from `next_obs`.

```
_edit_policy():
  _, candidates = generate_objects(memory.graph)
  for each zero-entropy obs+act pattern:
    find action label and obs label in pattern
    shadow-read the next_obs after this (obs, act)
    best_next = best_action_by_reward(shadow)
    policy.add_obs_branch(act_node, obs_condition, preferred=best_next)
  prune_memory(candidates)  # heap: remove surplus Ea when above 300-node limit
```

### Memory pruning (heap)

When `memory.node_count > MEMORY_LIMIT (300)`:
- For each zero-entropy pattern with support > keep (4):
  - Sort matches oldest-first
  - Keep only the newest `keep` matches
  - Remove the full event quad (act + obs + rew + done) for old matches
  - Never remove the active context (last_action_id, last_obs_id)

This keeps the memory as a **compressed heap** of recent high-quality patterns
rather than a flat sequence of all past events.

---

## Test results

```
test_reward_growth      PASS   cumulative intrinsic reward positive across all seeds
test_memory_bounded     PASS   memory stays below 2× limit with pruning
test_policy_specializes PASS   T-links created in all runs
test_zero_entropy_found PASS   generator discovers zero-entropy objects in all runs
```

Multi-agent comparison (300 steps each):

```
Seed  EnvR  IntR   Obs  T-lnk  ZeroH  Mem  Games
   0   0.0  13.8     8     12      1   60      4
   1   0.0  12.6     7     15      1   58      3
   2   0.0  16.7    11     18      4  270     70
   3   0.0  13.1     7     13      1   58      3
   4   0.0  13.0     7      8      1   58      3
```

Seed=2 discovers the most states (11), earns the most reward (16.7),
finds 4 zero-entropy objects, and plays 70 games — the policy
specialization caused more active exploration.

---

## Open questions

1. **Value learning**: shadow pointers currently use 1-step reward.
   Multi-step discounted returns would give better `best_action` estimates.

2. **Longer history objects**: `obs_prev + act_prev + obs_curr + act_curr`
   would encode 2-step context. The generator's `specialize` function
   can extend in this direction.

3. **Policy feedback into object search**: instead of searching from `act:$X`,
   start from the action nodes the current policy *actually uses* — focusing
   object discovery where the policy needs it most.

4. **Bisimulation grouping**: obs states that behave identically under all
   actions could be merged into one abstract state, reducing pattern space.

5. **Env reward integration**: currently only intrinsic rewards. Path reward
   implicitly guides toward obs:15, but explicit value propagation from
   the goal state would accelerate learning.
