# Instruction: Graph-First Agent Architecture

## Core Directive

**Every piece of state, every rule, every operation must be expressed as a graph
or a graph transformation. If you cannot point to a node or edge that encodes a
behaviour, that behaviour is hardcoded and must be removed.**

The test: serialize all graphs to JSON, reload them cold, and run. If the agent
behaves identically, there is no hardcoding.

---

## What This Means in Practice

| Allowed | Not Allowed |
|---|---|
| Env transitions encoded as `obs:X -N(action=A)-> obs:Y` edges | `if action == 0: col -= 1` inside executor code |
| Policy encoded as weighted N-edges in action graph | Priority list of actions in code |
| Terminal states as `terminal=True` attribute on obs nodes | `if obs in {5,7,11,12}: done = True` |
| Reward as `reward=1.0` attribute on obs nodes | `if obs == 15: reward = 1.0` |
| Loop counted by `count(loop)` node attached to En | `for _ in range(n):` inside transformer |
| Ea set encoded as `Ea -T-> member` edges | Python list of node IDs outside graph |

---

## Graph Vocabulary (shared across ALL graphs)

Every graph in the system — agent state, memory, env, action graph, compressed
graph — uses only these node types and edge types.

### Node Types

```
obs          observation state from the environment
act          action to take (label = "0","1","2","3")
rew          reward value (label = float as string)
done         terminal flag (label = "True"/"False")
En           edge-node: transition object between two nodes
             acts as a reified edge, carries action or role
Ea           aggregation set: marks a set of nodes via T-edges
             Ea -T-> n1, Ea -T-> n2, Ea -T-> n3
$X           wildcard variable: matches any node of compatible type
$X1,$X2,...  bound wildcard: once bound to a concrete node, stays bound
count        multiplicity node: "loop", "1", "<3", "inf"
             always attached to an En: En -N-> count(v)
AG           action graph container node
```

### Edge Types

```
N    normal transition (carries role= and optional weight=)
T    type / containment: Ea -T-> member, Ep -T-> pattern_node
M    match: concrete_node -M-> pattern_node
Tr   transformation link: pattern_node -Tr-> output_node
```

### Edge Roles (on N-edges)

```
next_action    obs -N(next_action)-> act
act_obs        act -N(act_obs)-> obs
obs_rew        obs -N(obs_rew)-> rew
rew_done       rew -N(rew_done)-> done
transition     obs:X -N(transition, action="A")-> obs:Y   [env graph]
generated      En-generated edges in compressed graph
```

---

## Loop Notation

A loop is not a Python `for` loop. It is a subgraph:

```
$X -N-> En -N-> $X        (self-loop: $X points back to itself)
En -N-> count(loop)       (the En fires repeatedly)
```

When filled with a binding {$X = act:1}:
```
act:1 -N-> En_0 -N-> act:1
En_0  -N-> count(loop)
```

A two-node cycle:
```
$X1 -N-> En -N-> $X2
$X2 -N-> En -N-> $X1
En  -N-> count(2)
```

---

## Ea Set Notation

An Ea node marks a set of concrete nodes as a family:

```
Ea:policy_v1 -T-> act:0
Ea:policy_v1 -T-> act:1
Ea:policy_v1 -T-> act:2
Ea:policy_v1 -T-> act:3
```

The Ea itself is the "name" of the set. Members keep their N-edges (the actual
policy transitions). Ea adds NO new semantics — it only labels the set.

A compressed memory is one where a small Ea graph (few nodes + edges) can
regenerate the same rewards as the full memory graph used as a policy.

---

## The Execution Pipeline

Everything flows through one function signature:

```
input_graph --[apply_transformation]--> output_graph --[score_as_policy]--> rewards
```

Three concrete forms:

```
(action_graph, memory_graph, env_graph) --[execute_step]--> (memory_graph, reward)

memory_graph --[transformer]--> candidate_graph

candidate_graph --[score_as_policy(env_graph, n_steps)]--> {path_r, obs_r, compress_r}
```

### Execute step (memory building)
1. Read pointer from action graph → follow N-edges → get action label
2. Look up `obs:current -N(transition, action=A)-> obs:next` in env graph
3. Write act/obs/rew/done nodes + edges to memory graph
4. Return updated memory

### Transformer (compression candidate generation)
1. Select a pattern graph (may have $X wildcards)
2. Select a binding set (concrete nodes from memory)
3. `fill_wildcard(pattern, binding, policy)` → concrete graph
4. Wrap result in Ea → candidate compressed graph

### Scorer (evaluation)
Run candidate_graph as action graph for N steps using execute_step.
Measure: path reward (BFS between obs pairs), obs reward (distinct obs count),
compression reward (candidate size / memory size).

---

## Semantic Consistency Tests

Before releasing any change, verify:

1. **Type closure**: every node in every graph has `type` in the known vocabulary.
2. **Ea integrity**: every `$Ea` node has at least one outgoing T-edge to a member.
3. **En integrity**: every `En` node has exactly one outgoing `N -N-> count` edge.
4. **Wildcard binding**: in any filled graph, no `$X` nodes remain unbound.
5. **Action reachability**: from the pointer, following N-edges always reaches an `act` node.
6. **Env completeness**: for every (obs, action) pair, the env graph has exactly one outgoing transition edge.

---

## Baseline Note

`Claude/agent.py` and `Claude/pipeline.py` are the baseline. They work but
contain imperative logic (e.g., `grid_step()` with if/else, Python dict for
policy weights). They are NOT graph-first. Keep them as reference — do not
modify to match this instruction. New work lives in `Claude/max_compression/`.
