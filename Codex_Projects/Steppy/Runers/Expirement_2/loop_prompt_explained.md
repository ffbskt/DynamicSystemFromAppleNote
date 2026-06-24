# Explained Cycle Prompt

This is the improved prompt shape used by Experiment 2.

```text
You receive string_seq_compact. Each event has:
- i = index
- a = action
- o = observation
- r = reward
- d = done

A cycle means a contiguous pattern that repeats at least two times in a row.

Find all three types:
- action_cycles: use only a values
- observation_cycles: use only o values
- event_cycles: use the full a+o+r+d event signature

Return at most 3 strongest cycles for each type so JSON stays short.

Example with 4 real-style events:
[
  {"i": 0, "a": 2, "o": 1, "r": 0.0, "d": false},
  {"i": 1, "a": 0, "o": 0, "r": 0.0, "d": false},
  {"i": 2, "a": 2, "o": 1, "r": 0.0, "d": false},
  {"i": 3, "a": 0, "o": 0, "r": 0.0, "d": false}
]

In this example:
- action cycle is [2, 0] repeated 2 times
- observation cycle is [1, 0] repeated 2 times
- event cycle is the two full events at indexes 0-1 repeated at indexes 2-3

Return JSON only:
{
  "action_cycles": [
    {"start": 0, "length": 2, "repeat_count": 2, "pattern": [2, 0]}
  ],
  "observation_cycles": [
    {"start": 0, "length": 2, "repeat_count": 2, "pattern": [1, 0]}
  ],
  "event_cycles": [
    {
      "start": 0,
      "length": 2,
      "repeat_count": 2,
      "pattern": ["a2-o1-r0-dfalse", "a0-o0-r0-dfalse"]
    }
  ],
  "summary": "short text"
}

Now analyze this string_seq_compact:
{string_seq_compact}
```
