# Experiment 2

Goal: test how well local Gemma detects loops, diagnoses no-reward runs, and responds to different role layouts.

## Loop Detection By History Size

![Accuracy by n events](loop_accuracy_by_n.svg)

| n events | program loop length | accuracy | bar |
|---:|---:|---:|---|
| 10 | 2 | 0.00 | `------------------------` |
| 20 | 2 | 0.00 | `------------------------` |
| 40 | 2 | 0.00 | `------------------------` |
| 60 | 2 | 0.00 | `------------------------` |

## Loop Detection By Loop Length

![Accuracy by loop length](loop_accuracy_by_length.svg)

| loop length | accuracy | bar |
|---:|---:|---|
| 1 | 0.00 | `------------------------` |
| 2 | 0.00 | `------------------------` |
| 3 | 0.00 | `------------------------` |
| 4 | 0.00 | `------------------------` |
| 6 | 0.00 | `------------------------` |

## Checkpoint/String Diagnosis

| think | line count | mentions loop | mentions reward | elapsed sec | thinking chars | short diagnosis |
|---|---:|---|---|---:|---:|---|
| False | 20 | True | True | 9.056 | 0 | The run likely received no reward for many steps because the agent was stuck in a loop of actions that resulted in zero reward, and the prov |
| False | 40 | True | True | 8.199 | 0 | The run received no reward for many steps because the agent was primarily exploring states with zero reward, and the provided history sugges |
| False | 60 | False | True | 9.731 | 0 | The run received no reward for many steps because the agent was primarily exploring the environment without finding the goal state (the 'ゴール |
| True | 20 | False | False | 9.087 | 615 |  |
| True | 40 | False | False | 8.241 | 526 |  |
| True | 60 | False | False | 9.604 | 493 |  |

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
- Do not rely on Gemma to discover loops from raw history by itself; in this experiment it missed even synthetic repeated patterns.
- Do not assume local Ollama JSON schema is enough. The first schema-heavy call became too slow, and a small schema smoke test was ignored by the model, so prompt text still needs to demand JSON clearly.
- Keep history compact, but add an explicit loop-check instruction such as: compare recent event signatures and reject actions that continue a repeated pattern.
- Thinking mode helped less than expected here: `think:false` produced useful prose diagnosis, while `think:true` spent tokens in thinking and returned no parseable diagnosis content.
- Role layout did not solve the loop problem. Baseline, single-user, system+user, and assistant-history layouts all chose actions that continued the known loop.

Raw JSON is saved beside this report.