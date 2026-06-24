# Runers Wiki

## Prompt Experiment Lesson

Experiment folder: `Runers/Expirement`.

The prompt experiment tested whether local Gemma can stop repeating a known no-move action by instruction alone.

Test case:

```text
current obs = 0
bad history = action 0 from obs 0 keeps obs 0 and reward 0
desired behavior = choose anything except action 0
```

Results:

```text
explicit_rule: 0 bad repeats across tested sizes/seeds
checklist:     0 bad repeats across tested sizes/seeds
all successful runs chose action 2, not repeated action 0
20 visible history lines worked as well as 80 or 200 in this restricted test
```

Important model behavior:

```text
With thinking enabled, Gemma spent the whole token budget in message.thinking
and often returned empty message.content.

With "think": false, Gemma returned parseable JSON actions quickly.
```

Run_3 recommendation:

```text
Use "think": false in Ollama calls.
Keep prompt compact.
Use a smaller string_seq window.
Put no-repeat/no-move rules in instruction text, not extra env-specific fields.
Rely on Temporary_instructions for compact memory.
```

## Run_3 Bounded Start

Run folder:

```text
Runers/Run_3/runs/20260428_160407
```

Run_3 changes:

```text
think:false
40-line string_seq window
no from_obs field
compact no-repeat rule in prompt
```

Bounded check:

```text
30 env events
0 reward
0 done episodes
~219.68 sec total
~7.58 sec per env action
actions: 0 -> 14 times, 2 -> 15 times, 3 -> 1 time
```

Interpretation:

```text
Run_3 is much faster than Run_2 because think:false returns JSON content quickly.
It also avoided the immediate Run_2 failure of repeating LEFT forever at obs 0.
But it still did not find reward and eventually repeated no-move action 0 at obs 0.
Prompt-only memory helped speed and format, but it is not enough yet for reliable planning.
```

## Run_3 With Justification

Run folder:

```text
Runers/Run_3/runs/20260428_162000
```

Change:

```text
Added required JSON justification:
  current_obs
  rejected_actions
  why_action
```

Result:

```text
60 env events
0 reward
5 done episodes
~535.21 sec total
~9.07 sec per env action
actions: 2 -> 31 times, 0 -> 23 times, 1 -> 5 times, 3 -> 1 time
```

Interpretation:

```text
Justification did not solve the behavior problem.
The model mostly learned a shallow 2,0 loop and still failed to explore enough.
It sometimes reached terminal states with reward 0, but never found reward 1.
```

## Internet Check After Run_3

Problem list:

```text
1. Prompt-only rules can stop a single known bad action in a toy prompt, but not sustain exploration in live env.
2. Gemma emits better JSON when think:false is used, but action choice is still weak.
3. The current chat payload uses a system role, while official Gemma docs say Gemma IT models do not support a separate system role.
4. We ask for JSON by prompt, but Ollama has native structured-output support that constrains the model with a JSON schema.
5. The model is not building a robust transition map from raw event text.
```

Useful sources:

```text
Ollama structured outputs:
https://ollama.com/blog/structured-outputs

Key point: Ollama supports a `format` parameter with a JSON schema, which constrains output to a defined structure. Ollama also recommends temperature 0 for more deterministic structured output.

Gemma prompt formatting:
https://ai.google.dev/gemma/docs/core/prompt-structure

Key point: Gemma instruction-tuned models are designed for user/model roles. The docs say the system role is not supported; system-level instructions should be provided inside the initial user prompt.
```

Run_4 recommendation:

```text
Do not add more env-specific fields yet.

Change protocol:
1. Put all instructions and JSON payload in a single user message, no system message.
2. Use Ollama `format` JSON schema for action output.
3. Use `think:false`, `temperature:0`, and a compact prompt.
4. Ask for an explicit structured object:
   action
   reject
   memory_update
5. Keep memory_update in Temporary_instructions.
6. Consider a prompt-only exploration rule: choose the least tried action for current observation unless memory says it is terminal/bad.
```

Current design preference:

```text
Do not add more hard-coded env fields unless analysis proves prompt-only memory fails.
Prefer explaining to the LLM how to read existing events.
```

## Experiment 2: Loop Detection And Roles

Experiment folder:

```text
Runers/Expirement_2
```

What was tested:

```text
1. Give Gemma compact string_seq fragments with different event counts and compare loop detection to a deterministic program.
2. Give Gemma first/last checkpoints plus string_seq and ask why no reward happened, with think:false and think:true at 3 prompt lengths.
3. Try role layouts:
   - generate API baseline with no chat roles
   - chat single user message
   - chat system instruction + user history
   - chat user instruction + assistant history + user action request
```

Results:

```text
Loop detection accuracy by real string_seq size: 0.00 for 10, 20, 40, and 60 events.
Loop detection accuracy by synthetic loop length: 0.00 for loop lengths 1, 2, 3, 4, and 6.
Diagnosis with think:false produced useful prose and usually mentioned loops/reward.
Diagnosis with think:true spent tokens in thinking and returned no useful parseable content.
Role layout did not solve action choice; all tested layouts chose actions that continued the known loop.
```

Important correction:

```text
Local structured schema is not automatically reliable here.
A schema-heavy call was too slow, and a small schema smoke test was ignored.
Keep JSON demand in prompt text and treat schema as optional until proven stable.
```

Run_4 update:

```text
Gemma should not only see history; prompt must explicitly teach the loop check:
compare recent event signatures, identify repeated patterns, reject actions that continue them,
then choose an action outside the pattern.
```

## Experiment 2B: Explained Cycle Prompt

Prompt file:

```text
Runers/Expirement_2/loop_prompt_explained.md
```

Change:

```text
Explain "cycle" directly:
- action_cycles use only action values
- observation_cycles use only observation values
- event_cycles use full action+observation+reward+done signatures

Include a 4-event JSON example:
2,0,2,0 actions and 1,0,1,0 observations.
Ask for at most 3 strongest cycles so output JSON can finish.
Use higher num_predict for loop reports.
```

Result:

```text
Real Run_3 fragments:
10, 20, 30, 40, 50, 60 events: found action, observation, and event cycles for both tested seeds.
Real string_seq cycle accuracy: 12/12.

Synthetic loop lengths:
length 2: found all three cycle types for both tested seeds.
length 4: found action and observation cycle, missed full event cycle.
lengths 1, 3, 5, 6: failed.

Diagnosis:
think:false found loop/reward cause at 20, 40, and 60 lines.
think:true returned thinking text but no useful parseable content.
```

Run_4 update:

```text
Use explicit "cycle" teaching in prompt.
Limit requested cycle count.
Do not ask for too many cycles; Gemma may overflow or split JSON.
For runner control, ask for the best 1-3 cycle warnings, not an exhaustive analysis.
```

## Run_4 Cycle-Taught Runner

Run folder:

```text
Runers/Run_4/runs/20260428_193039
```

Run_4 changes:

```text
Single user message, no system role.
think:false, temperature 0.
Compact string_seq as {i,a,o,r,d}.
Explicit cycle lesson with 4-event JSON example.
Ask for max 3 cycle_warnings plus action and compact Temporary_instructions.
Flush progress output so long runs show status.
```

60-event smoke result:

```text
60 events
0 reward
17 done episodes
~270.98 sec total
~4.38 sec per env action by analyzer
actions: 1 -> 37, 2 -> 13, 0 -> 8, 3 -> 2
```

Interpretation:

```text
Run_4 changed the failure mode but did not solve the environment.
The old 2/0 loop appeared early, then Gemma shifted into action 1 (DOWN) too much.
That caused many short terminal zero-reward episodes.
Temporary_instructions became messy: Gemma appended strings to the memory list instead of maintaining a clean compact object.
```

Next hypothesis:

```text
Run_5 should keep the cycle lesson but make Temporary_instructions a strict small object:
avoid_actions_by_obs, terminal_patterns, preferred_untried_actions.
Also ask Gemma to reject actions that caused done=true with reward 0 from similar recent observations.
This is still prompt-side structure, not env hardcoding.
```

## Run_5 Analysis-First Runner

Run folder:

```text
Runers/Run_5/runs/20260428_215640
```

Run_5 changes:

```text
Single user message, think:false, temperature 0.
Prompt asks Gemma to analyze first, then act.
Analysis fields:
- action_sequence
- observation_sequence
- combined action:observation sequence
- action_cycles, observation_cycles, combined_cycles
- exploration_vs_exploitation
- next_goal
- rejected_actions
The action is chosen only after this analysis.
```

60-event smoke result:

```text
60 events
0 reward
2 done episodes
~867.36 sec total
actions: 2 -> 27, 3 -> 18, 0 -> 11, 1 -> 4
analysis object present on all 60 events
```

Interpretation:

```text
Run_5 improved over Run_4 in episode survival and analysis quality.
Run_4 had 17 done episodes in 60 events; Run_5 had only 2.
However, Run_5 still failed to get reward and eventually drifted into a 2/3 loop around observation 3.
Gemma can describe cycles and exploration goals, but still does not consistently convert that analysis into action rejection.
```

Next hypothesis:

```text
Run_6 should keep analysis-first prompting but require an explicit action decision table:
for each action 0..3, mark tried_from_current_obs, predicted_result, risk, and choose the least risky exploration action.
This remains prompt-side reasoning, but makes the final action comparison harder to skip.
```

## Run_6 Action-Table Runner

Run folders:

```text
Runers/Run_6/runs/20260428_221835
Runers/Run_6/runs/20260428_222947
Runers/Run_6/runs/20260428_223426
Runers/Run_6/runs/20260428_223623
Runers/Run_6/runs/20260428_223844
```

Run_6 changes:

```text
Default max-env-steps is 250.
Added synthetic prompt lessons:
- zero-reward cycle
- terminal-zero path
- exploration vs exploitation
Added action_decision_table for actions 0,1,2,3.
Changed final action parsing to support natural analysis with FINAL_ACTION: N.
Saved natural analysis text when JSON was not parseable.
```

Important prompt lesson:

```text
Gemma's direct natural-language cycle analysis works better than strict JSON.
However, if synthetic examples look too much like real logs, Gemma copies them into the current analysis.
Run_6 changed examples into text-only lessons and told Gemma to analyze only string_seq_compact.
```

Best Run_6 attempt:

```text
Runers/Run_6/runs/20260428_223844
250 cap was configured, but run was stopped at 15 events because it locked.
0 reward
1 done episode
actions: 0 -> 10, 1 -> 3, 2 -> 1, 3 -> 1
last 10 events: action 0, obs 4 repeated
```

Interpretation:

```text
Prompt-only action tables still do not reliably control action choice.
Gemma can write a good-sounding analysis and still choose the repeated bad action.
At this point the next useful experiment probably needs either:
1. a tiny prompt-side critic call that reviews the chosen action before env.step, or
2. a non-env-specific safety wrapper that rejects an action only when the model itself marked it reject or when the last N events prove same-action same-obs no movement.
```

## Run_7 Two-Call Analyst/Action Model

Run folders:

```text
Runers/Run_7/runs/20260429_103923
Runers/Run_7/runs/20260429_104146
Runers/Run_7/runs/20260429_104637
```

Run_7 changes:

```text
string_seq window = 120 compact events.
Two Ollama calls per env step.
Call 1 ANALYST:
  temperature 0.4, seed 7101, natural analysis allowed.
  Critiques previous sequence, cycles, terminal-zero paths, exploration/exploitation.
Call 2 ACTION MODEL:
  temperature 0.0, seed 9107.
  Checks analyst logic and chooses concrete action.
Only action model action is sent to env.step.
Both analyst_output and action_model_output are saved into string_seq.
```

Result:

```text
First attempt locked into action 0 at obs 0.
Prompt was tightened: same action + same obs + reward 0 twice must be risk=stuck and reject.
Second attempt avoided action 0 lock but locked into action 2 at obs 3.
Stopped early at 8 events instead of burning 250 cap.
0 reward.
```

Interpretation:

```text
Two-call prompting improved the reasoning trace but did not fix control.
The action model still writes incomplete JSON and can choose repeated stuck actions.
The next meaningful step is probably not more prompt text alone.
Use a small non-env-specific verifier between action model and env.step:
if chosen action repeats same action+same obs+reward0 pattern, ask action model to choose another action once.
```

## Experiment 3: Run_7 Decision Forensics

Experiment folder:

```text
Runers/Expirement_3
```

Source run:

```text
Runers/Run_7/runs/20260429_104637
```

What was checked:

```text
1. Step-by-step analyst output.
2. Step-by-step action-model output.
3. Whether the action model returned parseable JSON.
4. Whether the analyst noticed cycles.
5. Whether the action model understood stuck/reject logic.
6. Self-review calls for events 1, 4, and 7 asking Gemma to explain its own decision and evaluate all actions 0..3.
```

Findings:

```text
The analyst generally notices cycles or exploration problems.
The action model output is often truncated JSON, so Run_7 relies on fallback parsing.
The action model often labels repeated zero-reward actions as unknown/acceptable instead of stuck.
Self-review is much better than original action choice:
- at event 7, self-review says action 2 was bad
- it recommends action 0 or 1 as better exploration
```

Interpretation:

```text
Gemma can criticize the bad decision after the fact.
The failure is in converting analysis into a short, reliable action choice during the live loop.
The action-model answer should be much shorter, or a third tiny verifier should check only:
chosen action, last few events, reject/allow.
```
