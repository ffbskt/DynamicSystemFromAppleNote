# Context, RAG, And Knowledge Graph Notes

Short summary of what we learned from papers and experiments.

## Core Problem

LLMs can answer correctly when context is small and explicit. They fail when one prompt mixes:

```text
parse text
infer state
remember constraints
plan path
verify path
format answer
```

So the goal is not “bigger context.” The goal is **smaller structured context plus verification**.

## Relevant Papers

Least-to-Most Prompting:

```text
Hard problem -> decompose into simple subproblems -> solve in order.
```

For grid/RL:

```text
Where am I?
What moves are legal?
What is known bad?
What is untried?
What action is best now?
```

ReAct:

```text
Thought -> Action -> Observation -> Thought -> Action -> Observation
```

For RL:

```text
LLM proposes action
env.step returns obs/reward/done
LLM/code updates memory
next step uses new observation
```

Lost in the Middle:

```text
Long context does not mean reliable use of facts.
Important facts buried in long prompts are often ignored.
```

Prompt compression / LLMLingua:

```text
Compress context, but preserve facts needed for the current decision.
```

GraphRAG / KG + LLM:

```text
Retrieve connected facts, not just similar text chunks.
Use graph neighborhoods and paths for reasoning.
```

## RAG vs Knowledge Graph

Naive RAG:

```text
query -> vector search -> text chunks -> LLM
```

Good for:

```text
finding relevant explanations
retrieving old reflections
semantic similarity
```

Weak for:

```text
exact transition verification
path validity
causal action effects
```

Knowledge Graph:

```text
typed node --typed edge with properties--> typed node
```

Example:

```text
obs:4 --action=2,reward=0,done=true--> obs:5
obs:14 --action=2,reward=1,done=true--> obs:15
```

Good for:

```text
checking if action is known terminal
finding paths to reward
detecting loops
retrieving current-state neighborhood
storing verified facts
```

## How LLM Connects To KG

The LLM should not read the whole graph.

Pipeline:

```text
current task/state
 -> graph query
 -> small subgraph
 -> serialize as JSON/table
 -> LLM chooses or explains
 -> verifier checks answer against graph
```

Example prompt context:

```json
{
  "current_obs": "4",
  "known_edges": [
    {"action": 0, "to": "4", "reward": 0, "done": false},
    {"action": 1, "to": "8", "reward": 0, "done": false},
    {"action": 2, "to": "5", "reward": 0, "done": true},
    {"action": 3, "to": "0", "reward": 0, "done": false}
  ],
  "goal": "explore new observations and avoid terminal-zero"
}
```

This is small and useful.

## How Graph Is Created

For RL, do not use LLM to write exact transitions.

Use code:

```text
before_obs = current obs
action = chosen action
after_obs, reward, done = env.step(action)
write edge before_obs --action/reward/done--> after_obs
```

Use LLM only for optional rules:

```text
"From obs 4, action 2 is terminal-zero; avoid during exploration."
```

But the source of truth is the edge.

## Context Size Rule

Good prompt context should contain:

```text
1 current state
5-12 relevant facts
1 task
1 output schema
```

If more is needed, split the task.

Bad context:

```text
20 full games + all memory + all prompts + ask for action
```

Good context:

```text
current obs
outgoing edges
untried actions
known terminal edges
shortest known reward path
```

## Run 9 Principle

Use this division:

```text
LLM handles ambiguous language and strategy.
Code handles truth and verification.
KG stores verified transition facts.
RAG retrieves optional text/reflection.
```

Action loop:

```text
1. graph retrieves current obs neighborhood
2. verifier removes known-bad actions
3. LLM chooses from safe candidates
4. env.step executes
5. code writes verified edge
6. repeat
```

Most important rule:

```text
Never trust LLM output directly when code can verify it.
```

