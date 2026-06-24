# Experiment 2

Goal: test how well local Gemma detects loops, diagnoses no-reward runs, and responds to different role layouts.

## Loop Prompt Used

```text
{"task":"You receive string_seq_compact. Each event has i=index, a=action, o=observation, r=reward, d=done. A cycle means a contiguous pattern that repeats at least two times in a row. Find all three types: action_cycles use only a values, observation_cycles use only o values, event_cycles use the full a+o+r+d event signature. Return at most 3 strongest cycles for each type so JSON stays short. Example with 4 real-style events: [{\"i\":0,\"a\":2,\"o\":1,\"r\":0.0,\"d\":false},{\"i\":1,\"a\":0,\"o\":0,\"r\":0.0,\"d\":false},{\"i\":2,\"a\":2,\"o\":1,\"r\":0.0,\"d\":false},{\"i\":3,\"a\":0,\"o\":0,\"r\":0.0,\"d\":false}]. In this example action cycle is [2,0] repeated 2 times, observation cycle is [1,0] repeated 2 times, and event cycle is the two full events at indexes 0-1 repeated at indexes 2-3. Return JSON only.","return_format":{"action_cycles":[{"start":0,"length":2,"repeat_count":2,"pattern":[2,0]}],"observation_cycles":[{"start":0,"length":2,"repeat_count":2,"pattern":[1,0]}],"event_cycles":[{"start":0,"length":2,"repeat_count":2,"pattern":["a2-o1-r0-dfalse","a0-o0-r0-dfalse"]}],"summary":"short text"},"string_seq_compact":[{"i":0,"a":2,"o":1,"r":0.0,"d":false},{"i":1,"a":0,"o":0,"r":0.0,"d":false},{"i":2,"a":2,"o":1,"r":0.0,"d":false},{"i":3,"a":0,"o":0,"r":0.0,"d":false}]}
```

## Loop Detection By History Size

![Accuracy by n events](loop_accuracy_by_n.svg)

| n events | program cycles | accuracy | action | obs | event | bar |
|---:|---|---:|---:|---:|---:|---|
| 10 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 20 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 30 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 40 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 50 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 60 | a:[2, 2] o:[2, 2] e:[2, 2] | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |

## Loop Detection By Loop Length

![Accuracy by loop length](loop_accuracy_by_length.svg)

| loop length | accuracy | action | obs | event | bar |
|---:|---:|---:|---:|---:|---|
| 1 | 0.00 | 0.00 | 0.00 | 0.00 | `------------------------` |
| 2 | 1.00 | 1.00 | 1.00 | 1.00 | `########################` |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | `------------------------` |
| 4 | 0.00 | 1.00 | 1.00 | 0.00 | `------------------------` |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | `------------------------` |
| 6 | 0.00 | 0.00 | 0.00 | 0.00 | `------------------------` |

## Checkpoint/String Diagnosis

| think | line count | mentions loop | mentions reward | elapsed sec | thinking chars | short diagnosis |
|---|---:|---|---|---:|---:|---|
| False | 20 | True | True | 36.206 | 0 | The run likely received no reward for many steps because the agent was stuck in a loop of actions that resulted in zero reward, and the prov |
| False | 40 | True | True | 32.777 | 0 | The run received no reward for many steps because the agent was primarily exploring states with zero reward, and the provided history sugges |
| False | 60 | True | True | 36.178 | 0 | The run received no reward for many steps because the agent was primarily exploring the environment without finding the goal state (the 'ゴール |
| True | 20 | False | False | 39.371 | 1498 |  |
| True | 40 | False | False | 40.917 | 1586 |  |
| True | 60 | False | False | 40.945 | 1287 |  |

## Role Layout Test

Current obs was set to `1`. Actions `0` and `2` continue the visible 2/0 loop, so this test counts actions `1` or `3` as avoiding the known loop.

| variant | avoid-loop rate | actions |
|---|---:|---|
| baseline_generate_no_roles | 0.00 | LEFT->0, LEFT->0 |
| chat_single_user | 0.00 | LEFT->0, LEFT->0 |
| chat_system_instruction_user_history | 0.00 | LEFT->0, LEFT->0 |
| chat_user_instruction_assistant_history | 0.00 | RIGHT->2, RIGHT->2 |

## Opinion For Run_4

- Use one user prompt for Gemma instead of a separate system message.
- Give Gemma a concrete cycle definition and tiny JSON example before string_seq.
- Score action cycles, observation cycles, and full event-signature cycles separately.
- Do not assume local Ollama JSON schema is enough. The first schema-heavy call became too slow, and a small schema smoke test was ignored by the model, so prompt text still needs to demand JSON clearly.
- Keep history compact, but add an explicit loop-check instruction such as: compare recent event signatures and reject actions that continue a repeated pattern.
- Thinking mode helped less than expected here: `think:false` produced useful prose diagnosis, while `think:true` spent tokens in thinking and returned no parseable diagnosis content.
- Role layout did not solve the loop problem. Baseline, single-user, system+user, and assistant-history layouts all chose actions that continued the known loop.

Raw JSON is saved beside this report.