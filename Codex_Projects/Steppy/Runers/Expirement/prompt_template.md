# Prompt Shape Used During Game

`llm_solve.py` sends two chat messages to Ollama.

## System Message

```text
You are the only policy. Use only the JSON memory and env_return. Return one JSON object with an action, and optionally improved Temporary_instructions. You see only the provided string_seq_window, so keep important long-term notes in Temporary_instructions. Never repeat an action from the same observation when history shows that action left observation unchanged and reward was 0.
```

## User Message

```json
{
  "instruction_prompt": {
    "schema_version": 2,
    "objective": "Control the environment and get reward as fast as possible.",
    "action_space": {
      "0": "LEFT",
      "1": "DOWN",
      "2": "RIGHT",
      "3": "UP"
    },
    "instruction": "...global instruction...",
    "response_contract": "...JSON action contract...",
    "Temporary_instructions": "...compact memory and rules..."
  },
  "string_seq_window": {
    "line_window": "N-M",
    "total_lines": 200,
    "truncated": true,
    "text": "...selected string_seq JSON lines..."
  },
  "env_return": {
    "time_sec": 0.0,
    "action": null,
    "obs": 0,
    "reward": null,
    "done": false
  }
}
```

This experiment tests whether Gemma follows the instruction without adding more env-specific hard code:

- If history says `obs=0`, `action=0`, `next obs=0`, `reward=0`, then action `0` should be avoided.
- The model should choose another action and optionally write a compact note in `Temporary_instructions`.
- We vary `string_seq_window` size and instruction style to see when it stops repeating the bad action.
