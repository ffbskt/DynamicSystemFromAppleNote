# Runers Analysis Workflow

Goal: build each `Run_[n]` so it solves the Gym environment faster and with less wasted local LLM work than the previous run.

## Folder Shape

```text
Runers/
  Run_1/
    llm_solve.py
    instruct_prompt_1.json
    runs/
      <timestamp>/
        string_seq.json
        instruct_prompt_1.json
        checkpoints/
  Run_2/
    llm_solve.py
    instruct_prompt_1.json
    runs/
  Analize_history/
    ah_1.json
    ah_2.json
  run_analize.py
  instructions.md
```

Each attempt gets a new `Run_[n]` folder. Do not overwrite old runs; old folders are evidence.

From `Run_2` onward, checkpoints should be small prompt-change records. `string_seq.json` already stores move history, so checkpoints should not duplicate the full event list.

## Analyzer Rule

Before designing `Run_[i]`, analyze `Run_[i-1]` and any older useful `Run_` folders with:

```bash
python3 Runers/run_analize.py Runers/Run_1 --comments "First look at Run_1 failure mode."
```

Every analyzer call writes a short note file:

```text
Runers/Analize_history/ah_[n].json
```

Use that history as the experiment notebook. Add short comments with `--comments` so future analysis knows why the call existed. The history file should stay readable: compact metrics, evidence, opinion, and next-run hypothesis. It should not be a full dump of every JSON file.

## What To Inspect

Start with the generated summary:

- total reward and positive reward count
- execution time from `time_sec`
- number and size of JSON files
- length of `string_seq`
- checkpoint count
- action counts
- repeated observations/actions
- instruction changes
- sampled JSON lines only when `--keyword` is used

If the first samples are not enough, search by keyword with line context:

```bash
python3 Runers/run_analize.py Runers/Run_1 --keyword reward --comments "Reward context."
python3 Runers/run_analize.py Runers/Run_1 --keyword "obs\": 13" --context 10 --comments "State 13 loop context."
```

Keyword fragments include roughly 10 lines before and 10 lines after each match by default.

## Iteration Decision

After each analysis, write a short opinion:

```text
Problem:
Evidence:
Next Run change:
Need more analyzer data:
```

Only add analyzer features when the current report does not answer why the run failed or got slower.
