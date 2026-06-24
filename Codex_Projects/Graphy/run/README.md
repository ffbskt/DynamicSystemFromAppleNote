# Graphy Run

This folder is the small experimental loop for learning a hidden environment
function from graph memory.

The philosophy is:

```text
we choose actions
env returns obs, reward, done
objects/patterns should explain env output with low entropy
```

Action entropy is not the target. Action is what we did. The target entropy is
only uncertainty in env output after conditioning on the object we know.

## Files

```text
colorizing_batch.py      generate action graphs, run env, write memory samples
joined_memory.py         build Ep/Ea objects, lift edges, count entropy
pointer.py               local RL-style pointer vision and one-node pattern glue
test_colorizing_batch.py tests for generation and memory shape
test_joined_memory.py    tests for gluing, hierarchy objects, entropy
last_batch/              generated fixture data
```

Run:

```bash
python3 /Users/mushroom/Documents/Codex/Projects/Graphy/run/colorizing_batch.py
python3 /Users/mushroom/Documents/Codex/Projects/Graphy/run/joined_memory.py
python3 -m unittest discover -s /Users/mushroom/Documents/Codex/Projects/Graphy/run -p 'test*.py'
```

## 1. Action Walks

`colorizing_batch.py` starts from random `$X<>` templates:

```text
$X -N-> $X -N-> ... -N-> $X
```

Then it replaces each `$X` node with one of four actions:

```text
0 = L
1 = Down
2 = R
3 = U
```

Main functions:

```python
generate_x_loop_graph(rng)
insert_actions(x_graph, rng)
run_action_graph(action_graph, steps=20)
run_batch(count=20, steps=20, seed=0)
batch_summary_table(batch_dir)
```

This produces many action policies before we know the env. Each policy is just
a graph walk through action nodes.

## 2. Memory Shape

Every env step is saved as:

```text
act -N(role=act_obs)-> obs
obs -N(role=obs_rew)-> rew
rew -N(role=rew_done)-> done
obs -N(role=next_action)-> next act
```

`done` is below `rew`, not on the main action path. This was the important
shape fix; loading the batch into one graph is only plumbing so all occurrences
can be analyzed together.

## 3. One-Node Objects

`glue_one_node_patterns(graph)` creates one `$Ep` pattern object per unique
node label/type:

```text
Ep:obs:3
Ep:act:1
Ep:rew:0.0
Ep:done:False
```

For every concrete memory occurrence it creates one `$Ea`:

```text
concrete entity -T(role=Ea)-> $Ea
$Ea -T(role=Ep)-> $Ep
concrete entity -M(role=match)-> copied pattern node
$Ep -T(role=pattern)-> copied pattern node
```

This is the simplest object layer. It tells us how often each concrete label
appears and lets us lift memory edges into weighted pattern edges.

Main functions:

```python
glue_one_node_patterns(graph)
node_stats(graph, node_type, label)
agents_for_observation(graph, observation)
transfer_memory_edges_to_patterns(graph)
build_ep_hierarchy_object(graph)
```

`transfer_memory_edges_to_patterns` turns repeated concrete edges into weighted
pattern edges:

```text
Pattern:obs:1 -N(role=next_action, weight=count)-> Pattern:act:1
```

`build_ep_hierarchy_object` then makes an upper object containing the one-node
`$Ep` nodes and their weighted links.

## 3.1 Pointer Collection

`MemoryPointer.start(graph)` stands on the latest observation and sees a local
memory window, default `300` nodes. It creates three self-contained one-node
pointer agents:

```text
Pointer1: label=current, type=current   example: label=1, type=obs
Pointer2: label=$X,      type=current   example: label=$X, type=obs
Pointer3: label=$X,      type=$X        any visible memory node
```

Each pointer creates its own pattern and glue:

```text
memory node -> Ea
Ea -> Ep
Ep -> pattern node
Ea -> pattern node
memory node -> pattern node
```

Main functions:

```python
MemoryPointer.start(graph)
MemoryPointer.agents(graph)
MemoryPointer.glue_collection(graph)
MemoryPointer.trajectory_collection(graph)
MemoryPointer.glue_trajectory_collection(graph)
```

Each `PointerAgent` owns its matched start nodes, trajectories, motion count,
and `energy_score`. The agent starts one motion process from every matched node.
On each outgoing memory edge it moves with cost `-0.001`; if a node has several
outgoing edges, the motion splits and every branch contributes to total
`motion_count` and `energy_score`. A trajectory stops when its next node is
already another seed of the same pointer agent, when it reaches a dead end, or
when it would cycle through its own previous nodes. Equal trajectories are
grouped into trajectory `$Ep/$Ea` glue objects.

## 4. Pair Objects

The next useful object is `(current obs, action)`.

`glue_obs_act_pair_patterns(graph)` creates pair `$Ep` objects for concrete
memory edges:

```text
obs:i -N(role=next_action)-> act:j
```

as:

```text
Ep:pair:obs:i:act:j -T(role=pattern)-> copied obs:i
Ep:pair:obs:i:act:j -T(role=pattern)-> copied act:j
copied obs:i -N(role=next_action)-> copied act:j
```

Each concrete pair occurrence has one `$Ea`:

```text
concrete obs:i -T(role=Ea)-> pair $Ea
concrete act:j -T(role=Ea)-> pair $Ea
pair $Ea -T(role=Ep)-> Ep:pair:obs:i:act:j
```

Then `transfer_obs_act_pair_edges(graph)` links pair objects by following:

```text
(obs:t -> act:t+1) then act:t+1 -> obs:t+1 -> act:t+2
```

and writing:

```text
Ep:pair:(obs:t, act:t+1) -N(role=pair_next, weight=count)->
Ep:pair:(obs:t+1, act:t+2)
```

Main functions:

```python
glue_obs_act_pair_patterns(graph)
transfer_obs_act_pair_edges(graph)
build_obs_act_pair_hierarchy_object(graph)
```

## 5. Entropy

`pattern_entropy(graph, ep_id)` is structural entropy. It is useful for checking
graph branching, but it can count uncertainty from the action policy. That is
not the main hidden-env objective.

The env objective is:

```text
context = object we know
output  = next obs + reward + done
```

Main env entropy functions:

```python
env_output_entropy_unique_nodes(graph)
env_output_entropy_obs_act_pairs(graph)
```

`env_output_entropy_unique_nodes` measures:

```text
H(next_obs, rew, done | action)
```

`env_output_entropy_obs_act_pairs` measures:

```text
H(next_obs, rew, done | current_obs, action)
```

Current fixture result:

```text
action only:
  weighted entropy = 1.6560350819218843
  contexts = 4
  samples = 400

obs + action:
  weighted entropy = 0.0
  contexts = 37
  samples = 399
```

So the current memory says: action alone is not enough, but `obs + action`
fully explains the env output. The first action has no previous observation
context, so pair samples are `399` instead of `400`. Reset links use their
`reset_obs` label as current observation to avoid fake randomness at episode
boundaries.

## 6. Path Utilities

These are helper tools, not the main objective:

```python
concrete_abstraction_level_subgraph(graph, ep_id)
abstraction_level_edge_lines(graph, ep_id, limit=20)
ranked_state_paths(graph, start_obs="0", target_obs="8")
state_path_table(paths)
```

They print abstraction-level edges and rank concrete memory paths between
observations.

## What We Built

In this branch of work we built:

```text
path_v2/ loop-aware flexible pattern search with En options
neighbour/ exact, random, and beam search policies for generated graph samples
run/colorizing_batch.py random action-graph generation and env rollout
run/joined_memory.py Ep/Ea gluing, weighted abstraction edges, env entropy
run/last_batch/ reproducible 20-run fixture
```

The important current result is the move from structural pattern matching to
predictive objects:

```text
$X<> is universal: support max, size min, prediction weak
action-only object: support high, env entropy still high
obs+action object: support still repeated, env entropy zero in this fixture
```

## Open Questions

The next layer is an automatic object container:

```text
object = pattern + matches + support + size + entropy + score
```

Questions to settle:

```text
1. What exact score balances support, pattern size, and env entropy?
2. Which refinements do we try first: label, type, edge role, neighbor, history?
3. When do we stop extending a path because support becomes too low?
4. How do we create abstract obs classes, not only concrete obs labels?
5. Do we use bisimulation-style grouping for obs that behave the same under actions?
6. When should a learned object feed back into the action-walk policy?
```

The likely next algorithm is:

```text
start with $X<>
specialize candidate patterns
glue matches with Ea/Ep
score by support, size, and H(env output | object)
keep repeated low-entropy objects
group concrete objects that share the same transition behavior
repeat
```
