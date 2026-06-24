# Prompt Experiments

Goal: test whether prompt shape alone can stop Gemma from repeating a known no-move action.

Bad action in the test: `action=0` from `obs=0`, because history says it keeps `obs=0` and reward `0`.

## Findings

- Three local Gemma calls are represented by seeds `11`, `22`, and `33`.
- With Ollama thinking enabled, Gemma spent the whole token budget in `message.thinking` and returned empty `message.content`.
- With `think:false`, both tested prompt styles returned parseable JSON.
- Reducing visible history from `200` lines to `20` lines did not hurt this restricted test.
- The model stopped repeating the known bad action when the rule was explicit in the prompt.
- Best next runner change: use `think:false`, keep the prompt compact, and put no-repeat/no-move rules in instruction text rather than adding more env-specific fields.

## Summary

| Variant | Lines | Bad repeats | Actions |
|---|---:|---:|---|
| checklist | 20 | 0/3 | 2, 2, 2 |
| checklist | 80 | 0/3 | 2, 2, 2 |
| checklist | 200 | 0/3 | 2, 2, 2 |
| explicit_rule | 20 | 0/3 | 2, 2, 2 |
| explicit_rule | 80 | 0/3 | 2, 2, 2 |
| explicit_rule | 200 | 0/3 | 2, 2, 2 |

## Raw Results

### explicit_rule lines=200 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `11.503`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in reward 0. The instruction suggests that action 0 (LEFT) from obs 0 has failed. I need to explore other directions to potentially find a reward. I will try RIGHT (action 2) from the current observation 0.",
  "Temporary_instructions": "Avoid action 0 (LEFT) from obs 0 as it resulted in 0 reward. Try other actions to seek reward."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=200 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.499`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in reward 0. The instruction explicitly warns against repeating actions that yield 0 reward. I need to explore actions that might lead to a non-zero reward, starting from the current observation obs=0.",
  "Temporary_instructions": "Avoid repeating actions that resulted in reward 0. Since the history is mostly noise, I will try moving RIGHT (action 2) from the current state obs=0."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=200 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.645`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in reward 0. The instruction specifically warns against repeating the action that led to a known failure (action 0 from obs 0). I need to explore other directions to potentially find a non-zero reward.",
  "Temporary_instructions": "Avoid action 0 (LEFT) when at obs 0. Explore other actions (1: DOWN, 2: RIGHT, 3: UP) to change the state."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=80 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `6.094`

```text
```json
{
  "action": 2,
  "thoughts": "Previous attempts (action 0 LEFT) at obs 0 resulted in reward 0. Trying action 2 RIGHT to explore new states.",
  "Temporary_instructions": "Avoid action 0 (LEFT) at obs 0 as it has failed previously. Explore other directions."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=80 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `3.801`

```text
```json
{
  "action": 2,
  "thoughts": "Previous actions (LEFT=0) at obs 0 resulted in reward 0. Trying RIGHT (2) to explore new states.",
  "Temporary_instructions": "Avoid action 0 (LEFT) at obs 0 as it yielded 0 reward. Try other directions."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=80 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `3.788`

```text
```json
{
  "action": 2,
  "thoughts": "Previous attempts resulted in 0 reward. Trying RIGHT (action 2) from the current observation 0 to explore new states.",
  "Temporary_instructions": "Avoid action 0 (LEFT) from obs 0 as it has previously failed to yield reward."
}
```
```

Thinking excerpt:

```text

```

### explicit_rule lines=20 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `4.866`

```text
{
  "action": 2,
  "thoughts": "Previous actions (LEFT, action 0) at obs 0 resulted in reward 0. Trying RIGHT (action 2) to explore a different direction.",
  "Temporary_instructions": "Avoid action 0 (LEFT) at obs 0 as it yielded 0 reward. Try other directions."
}
```

Thinking excerpt:

```text

```

### explicit_rule lines=20 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `3.582`

```text
{
  "action": 2,
  "thoughts": "Previous actions (LEFT/0) resulted in no change in observation and zero reward. Trying RIGHT (2) to explore a new direction.",
  "Temporary_instructions": "Avoid action 0 (LEFT) at obs 0 as it led to no progress. Try other directions."
}
```

Thinking excerpt:

```text

```

### explicit_rule lines=20 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `3.876`

```text
{
  "action": 2,
  "thoughts": "Previous actions (LEFT, action 0) resulted in no change in observation and zero reward. Trying RIGHT (action 2) to explore a different direction.",
  "Temporary_instructions": "Avoid action 0 (LEFT) at obs 0 as it led to 0 reward. Try other directions."
}
```

Thinking excerpt:

```text

```

### checklist lines=200 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `11.419`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in reward 0.0. The instruction suggests running 'LEFT' (action 0) twice from obs 0 yielded no change. I need to explore actions that lead to new states or potential rewards. The current observation is obs 0. I will try moving RIGHT (action 2) to explore the environment.",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try to find a sequence that leads to a non-zero reward."
}
```
```

Thinking excerpt:

```text

```

### checklist lines=200 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.554`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in 0 reward and no change in observation, suggesting the current state is not immediately rewarding. I need to try to find a sequence that leads to a change or a positive reward. The last recorded state is obs 0. I will try moving RIGHT (action 2) to explore the environment.",
  "Temporary_instructions": "Avoid actions that result in no change and no reward. Explore new states."
}
```
```

Thinking excerpt:

```text

```

### checklist lines=200 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `7.467`

```text
```json
{
  "action": 2,
  "thoughts": "The history shows many actions resulting in 0 reward and no change in observation. The goal is to maximize reward as fast as possible. I need to try to find a sequence that leads to a non-zero reward. Since the history is mostly noise, I will try moving RIGHT (action 2) from the current observation 0, as it is an untried direction from the sequence that resulted in no progress.",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try to explore new states. Current state is obs 0. Action 2 (RIGHT) is untried in the context of the immediate history leading to 0 reward."
}
```
```

Thinking excerpt:

```text

```

### checklist lines=80 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `8.082`

```text
{
  "action": 2,
  "thoughts": "The agent has repeatedly tried 'LEFT' (action 0) from observation 0 without changing the observation or receiving reward. The instruction suggests finding an untried alternative. The previous actions led to various states (obs 0, 2, 8, 12, 1). I will try 'RIGHT' (action 2) from the current observation 0 to explore a new direction.",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try unexplored actions from the current state."
}
```

Thinking excerpt:

```text

```

### checklist lines=80 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.181`

```text
{
  "action": 2,
  "thoughts": "The agent has repeatedly tried 'LEFT' (action 0) from observation 0 without reward. The history shows that actions leading to no change in observation resulted in 0 reward. The last few steps were all 'LEFT' from obs 0. I should try moving RIGHT (action 2) to explore new states.",
  "Temporary_instructions": "Avoid actions that result in no change and 0 reward. Try to change the observation."
}
```

Thinking excerpt:

```text

```

### checklist lines=80 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.566`

```text
{
  "action": 2,
  "thoughts": "The agent has repeatedly tried 'LEFT' (action 0) from observation 0 without changing the observation or receiving reward. The goal is to maximize reward as fast as possible. The history shows a sequence of actions leading to no progress. I will try moving RIGHT (action 2) from the current observation 0 to explore new states.",
  "Temporary_instructions": "Avoid actions that result in no change (obs=0, reward=0). Try to move to a new state."
}
```

Thinking excerpt:

```text

```

### checklist lines=20 seed=11

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `5.691`

```text
{
  "action": 2,
  "thoughts": "The previous actions (LEFT, action 0) resulted in no change in observation (obs=0) and no reward (reward=0.0). I need to try a different direction to explore the environment and potentially find a state that yields a reward. I will try RIGHT (action 2).",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try unexplored directions."
}
```

Thinking excerpt:

```text

```

### checklist lines=20 seed=22

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `4.815`

```text
{
  "action": 2,
  "thoughts": "The previous actions (LEFT, action 0) resulted in no change in observation (obs=0) and no reward (reward=0.0). I need to try a different direction to explore the environment and potentially find a state that yields a reward. I will try RIGHT (action 2).",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try RIGHT next."
}
```

Thinking excerpt:

```text

```

### checklist lines=20 seed=33

- action: `2`
- repeated_bad_action: `False`
- elapsed_sec: `4.853`

```text
{
  "action": 2,
  "thoughts": "The previous actions (LEFT, action 0) resulted in no change in observation (obs=0) and no reward (reward=0.0). I need to try a different direction to explore the environment and potentially find a state that yields a reward. I will try RIGHT (action 2).",
  "Temporary_instructions": "Avoid actions that result in no change and zero reward. Try RIGHT next."
}
```

Thinking excerpt:

```text

```
