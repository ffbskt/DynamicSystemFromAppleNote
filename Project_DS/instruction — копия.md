# Project_DS Instruction: All Is Path

This project starts from one rule:

```text
All is path.
```

A node is a trivial path. An edge is a path step. A loop is an identity or
equal to path of repetited nodes. Path family - is subgraph with loops or direvations and could cover all possible paths in this subgraph (Ex: a<"En:loop <3"> could be a, a-a, a-a-a). A function is a graph transformation.

We have a close loop. The goal is create smallest generation graph allign with environment.

pointer in the graph generate next graph. Pointers want to know how to get reward or find a new states not contracted to existed. We began from general family $X<loop> that could cover any graph. Pointer could have only concrete trajectory (or sequence). 
---------------------------------------------
In first we need step we need generate action graph. We use three transformation functions and pointer agent.
Input graph $X<loop>,  
1) pattern $X<loop> trnasform to $X<loop>->$X - add new node to any node
2) pattern $X, $X to $X->$X - add edge to any two old nodes 
3) pattern $X to $X<loop> - add loop
 Pointers is stay in every input graph node whare was a match with pattern. than pointer choose to move???? - not correct $X<loop> make just 10 nodes with random id linked with each other and do not care!!! (add some vave to uniform distribution on ids prob) 
 Transformation 1,2,3 it is already specification of that behavior. We could compress graph as transformation list (but not only 1,2,3 rules, but also coordinates of pointers we need (we need patterns more concrete where run transform) - we should call it).

 Find patterns than make hiararchy it is backward task - compress by transformation upper nodes to down.  

 Act graph created by random $X and link table / or make strategy by word sentences and act graphs.
 Run game with act graph, find objects it is where transform privious pattern - pattern could be continuous or not, some transformation could be missed (we need find seq of missing transformations). 
--------------------------------------------------

Everything we are doing is:

```text
find new paths
name useful paths as objects
find connections/compositions between objects
use graph transformation to create better objects
reduce entropy so the path to reward becomes clearer
```

The purpose is not only compression. Compression is useful because it creates
objects that make hidden structure visible. If a new object reduces uncertainty
about `obs`, `rew`, or `done`, then it is closer to the path that explains
reward.

## HoTT Reading

We use HoTT as the conceptual language, but Project_DS is construction-first.

```text
HoTT type / family        Project_DS object family, often represented by $Ep/$Ea
HoTT term / witness       concrete path or generated subgraph
HoTT path / equality      gluing by pattern, with match evidence
HoTT transport            move structure through a match/binding into new graph
HoTT ap                   apply a function/substitution to a path
HoTT composition          compose paths or path objects
HoTT inverse              reverse a path, if policy permits
HoTT induction            next transport functions arise from previous transports
```

Important difference:

```text
HoTT usually starts with an equality proof.
Project_DS often starts with matching/alignment and builds the equality evidence.
```

So equality in Project_DS is realized as gluing by pattern:

```text
concrete path/object -M-> pattern node/path
concrete path/object -T-> $Ea
$Ea                  -T-> $Ep
$Ep                  -T-> copied pattern
```

The pattern can be exact:

```text
act1 -> obs3
```

or very fuzzy:

```text
$X<loop>
```

which can mean "equal to any structure accepted by this loop policy".

Order is also path information. If an object is equal to an ordered sequence,
we must keep the order as graph-visible evidence, for example by path order,
count, or sequence nodes. This is like numbers: equality is not only the same
bag of pieces, but the same ordered construction under a policy.

Related older Graphy design note:
[`Graphy/paths/CONCEPT_01.md`](/Users/mushroom/Documents/Codex/Projects/Graphy/paths/CONCEPT_01.md).
Project_DS is not Graphy, but it is closely related and uses this document as
background for paths, transport, `En`, and path-family compression.

## Core Graph Vocabulary

Keep the implementation small:

```text
node     ordinary data node; also a trivial path
$Ep      stored pattern/object family container
$Ea      concrete aggregation/path witness; one node can still be a path
$Etr     transform-template container
En       edge-node / transition / loop instruction
count    multiplicity or bound: 0, n, all, <n, =n, >n, loop
$X       wildcard variable
$X1      bound wildcard variable
N        normal semantic path edge
T        containment/gluing edge
M        match/materialization edge
Tr       transformation/transport edge
O        output edge
Bind     explicit variable binding edge, when needed
```

`$Ea` is not merely a Python set. It is evidence of an aggregated path/object.
Even one concrete node can be an `$Ea` path witness. A loop can point to an
`$Ea`, meaning "repeat this whole aggregated path".

Every semantic object must have a sentence explaining what it is equal to or
what family it covers. This applies especially to `$Ea`, `$Ep`, `$Etr`, `En`,
`$X`, and named loop/count objects. Examples:

```text
$Ea_env_map is equal to the family of all legal env transition paths.
$Etr_action_loop is equal to the transform that materializes one action loop.
En_child_all is equal to any child-link path accepted by this loop policy.
$X<loop> is equal to any structure accepted by this loop policy.
```

`$Ea` can mark one path, but it can also mark a path family: a compact object
that covers or generates many paths. It should have fields/attrs such as
`stype`, `mode`, `coverage`, or `policy` when that helps make the meaning
replayable.

Important side goal:

```text
Env graph map:
16 obs nodes
4 action labels from each obs
one transition path for every (obs, action)
```

This whole env transition map can be one `$Ea` path family:

```text
$Ea_env_transition_map
  covers all obs --act--> obs paths
  full cover
  minimal entropy for env transition lookup
  no repetition needed
```

This is the kind of object we want to achieve by transport and composition:
not by hardcoding the grid, but by transporting/composing transition structure
until the `$Ea` family covers all legal env paths in a compact form.

Every executable `En` should have graph-visible parameters:

```text
loop=True/False
max_num=0, n, all, <n, =n, >n
connection_type=children, parents, links
```

Policy must be explicit or reconstructable. If a path is exact, loose,
canonical, generator-only, or proof-only, that mode must be visible in the
graph or in the named function that produces the graph.

## Examples Are Required

Every semantic rule and every transformation concept must have an executable
example in `Readme_examples/examples/`.

The rule is:

```text
concept text -> example function -> test -> optional visualization
```

If a concept cannot be shown by a small graph example, then the concept is not
clear enough yet. Do not add it to the core library. Put it in examples first,
make it executable, then add tests that prove the intended behavior.

Examples should answer:

```text
which graph/path is input?
which object/equality/transport is created?
which edges prove the construction?
what coverage, mistakes, or entropy effect should be measured?
```

Visual concepts should also have a visualisation helper or rendered example in
`Readme_examples/visualisation/`. Transformation concepts should prefer the
square `$Etr` neighborhood layout:

```text
input concrete paths    pattern nodes
input $Ea               $Ep
output $Ea              $Etr
output concrete paths   transform nodes
```

## Transport And Dependent Functions

Transport is the main construction mechanism.

In HoTT:

```text
p : a = b
transport P p : P(a) -> P(b)
```

In Project_DS construction form:

```text
match pattern variables
bind variables by policy
move an abstract path family onto concrete nodes
materialize the transported graph
store the trace/evidence
```

A dependent function is a choice whose allowed output depends on the input
pattern node.

Example:

```text
Allowed($X)                  = any action node
Allowed(act1)                = only act1 nodes
Allowed($X1)                 = the same value already bound to $X1
Allowed(En max_num=2 child)  = up to two child links
```

So a binding is a dependent function:

```text
sigma : Π(pattern_node), Allowed(pattern_node)
```

For an action family:

```text
actions = {act1, act2, act3, act4}
pattern = $X<loop>
sigma($X at step 0) = act1
sigma($X at step 1) = act3
sigma($X at step 2) = act2
```

Transporting the abstract pattern through `sigma` creates the concrete action
path:

```text
act1 -> act3 -> act2
```

This is why action graph generation should not be hardcoded. It should be a
transport of a path family over a dependent binding policy.

## Agents And Transport

Transport is realised by **Agents**. The same Agent shape is reused across the
project; specialisations differ only in which action atoms they carry and
where each atom's effect lands.

```text
action_graph     a $X<loop>-class graph; nodes labelled with action atoms;
                 weighted N edges; second slot kept for the candidate/next version
memory_graph     the agent's record; also a $X<loop>-class graph; may contain
                 multiple regions
action_pointer   position in action_graph; advances each tick by sampling
                 outgoing N edges by weight
memory_pointer   position in memory_graph; one per addressable region
vision           depth-2 neighbourhood read from a memory_pointer
                 (current node + 1-hop + 2-hop)
tick(rng)        read atom at action_pointer
                 -> execute its effect on memory_graph using vision
                 -> sample next outgoing N edge by weight
                 -> move action_pointer
```

`$X<loop>` is an **equality class**, not a literal two-node loop. The defining
rule:

```text
a node belongs to the class if it has an outgoing edge to another node also
in the class.
```

Any connected graph whose nodes meet this acceptance condition counts. Both
`action_graph` and `memory_graph` are `$X<loop>` instances.

### Pointer Agent (PA)

Atoms (the choice among them is uniform random; vision does not influence
which atom fires, only WHICH old node it targets):

```text
create_new       add a new $X node + edge from memory_pointer;
                 move pointer to it
step_existing    use vision; pick a 1- or 2-hop neighbour; move pointer there
add_back         use vision; pick a visible old node; add edge from
                 memory_pointer to it (pointer stays)
```

PA's effect lands in its own `memory_graph`. PA's `memory_graph` IS the
generated `$Etr` template that later agents consume.

### Environment Agent (EA)

Atoms:

```text
act_0, act_1, act_2, act_3   send the action index to env;
                              receive obs/rew/done
```

EA's effect lands in env. The env response writes the standard
`act -> obs -> rew -> done` event chain into EA's `memory_graph`.

### Substitution Agent (SA)

SA's `memory_graph` has two regions:

```text
region X         PA's output (the connected $X graph)
region actions   $Ea_actions: act_0..act_3 gathered under one aggregation
                 by T edges; SA's act pointer can move to any act node
```

SA carries **two memory pointers**, one per region. They move or stay
separately and can be connected by M and Tr edges.

Atoms:

```text
move_act_pointer    traverse the act region
move_x_pointer      traverse the X region (using depth-2 vision)
match               M-glue: connect current act node to current X node by M
transport           Tr-link: pattern $X transported to 0/1/many $X positions
substitute          materialise: copy the matched concrete into each Tr target
```

SA's effect lands in its own `memory_graph`; the substituted graph is the
act-graph.

### Termination

Stop is graph-visible on the `En` count semantics already in the vocabulary
(`<n`, `=n`, `>n`, `all`, `loop`). The count on an edge is a **family-class
bound**, in the sense Graphy uses for family graphs: `$X<loop with edge <4>`
denotes the class of `$X<loop>`-graphs in which that edge has multiplicity
strictly less than 4. PA terminating when the bound is exhausted is just the
consequence of the materialised graph hitting its class limit at that edge;
the agent terminates when no traversable outgoing edges remain at
`action_pointer`. Stop patterns compose later for richer termination.

### Bootstrap And Second Action_Graph Track

The first `action_graph` for each agent is hand-built. The active
`action_graph` is itself a **class** (a pattern, `$Ep`-like): many graphs
satisfy it. The agent therefore keeps a **second track** alongside the active
one — the **concrete materialised instance** (`$Ea`-like) recording the exact
action_graph sequence the pointer is walking / has walked. The class fixes
what is allowed; the second track fixes what actually happened. Upper agents
(transports) can rewrite the class, or edit the instance, independently.

### Composition Of Agents

The path `PA · SA · EA` produces concrete env behaviour from abstract pointer
walks. Each step is one agent's run on the prior agent's `memory_graph`. The
composition itself is a path object in transformation-space; `Tr` edges record
which agent ran on which `memory_graph`, so "two compositions produce the same
family" becomes a graph fact, not a Python observation.

## Map Of Steps

### 1. Create Action Graph Functions

First create functions that generate action graphs using only actions.

Input:

```text
act1, act2, act3, act4
$X<loop> or other path-family pattern
binding policy
generation policy
```

Output:

```text
concrete action graph
```

This must be HoTT/path logic, not hardcoded action sequences. The function is a
transport:

```text
abstract path family over $X
transported through dependent function sigma
materialized as concrete action path/graph
```

This is the basic form of:

```text
substitution / instantiation / ap of a path family
```

The action graph is already an object: a generated path family over concrete
actions.

### 2. Create Objects And Equalities

Next create many kinds of objects and equality patterns.

This step uses the same transport idea as step 1, but it does not only create
action families. It creates pattern/equality families.

Examples to test:

```text
nodes with two loops are equal
acts that move only to nodes with equal number of loops are equal
if implementation
multiple-if implementation
not implementation: this path has no repeated nodes
```

Each object/equality must produce statistics:

```text
coverage: how many memory/path objects it covers
support: how many witnesses/gluings exist
mistakes: what was missing, extra, or contradictory
entropy_before
entropy_after
entropy_reduction with this object alone
entropy_reduction with other objects
```

The goal is not to declare equality abstractly. The goal is to build equality
objects that reduce ambiguity. If a new object reduces uncertainty about the
environment output, then it is useful.

Pattern equality can be exact or fuzzy:

```text
exact:        obs3 -> act1
typed:        obs:$X -> act:$X1
loop-fuzzy:   $X<loop>
negative:     path with no repeated nodes
conditional:  if condition path exists, use branch A else branch B
```

All of these must be graph-visible objects, not hidden Python branches.

### 3. Search Paths And Compose

After we have memory and objects, we search paths and compositions.

Example:

```text
pointer is at obs3
goal is obs6
memory has obs3 -> ... -> obs7
memory has obs7 -> ... -> obs6
```

Then we compose:

```text
(obs3 -> ... -> obs7) · (obs7 -> ... -> obs6)
  = obs3 -> ... -> obs6
```

This is ordinary path composition.

Search should work both on concrete memory and on object paths:

```text
concrete node path
$Ea path object
$Ep pattern path
transported/generated path
```

The result should preserve evidence:

```text
which subpaths were used
where they joined
which equality/gluing allowed the composition
what cost/mistakes were accumulated
```

### 4. Advanced Composition In The Action Graph

After step 2, the action graph can contain many new objects. These objects can
be used in path composition and in action graph reduction/generalization.

We can apply transport to these objects:

```text
object pattern
binding from current memory/action context
transported action subgraph
```

Example:

```text
No direct path from obs2 to obs4 is known.
But another path has an equal composition under new objects:
  Not(...)
  If(...)
  Ea object family
```

Then we can use that equality to propose or generate an action graph route.

This step is where reduction and generalization enter:

```text
compress repeated action subpaths
replace concrete paths by object paths
expand object paths when execution needs concrete actions
compare alternative compositions by entropy/cost/reward evidence
```

The exact policy will be edited later, but the rule is stable:

```text
composition must remember which object/equality made it legal.
```

### 5. Induction: Transport Creates Future Transport

Finally, every function is itself a path and a transport of previous paths.

Action graph evolution is the result of transport:

```text
old action graph
new object/equality evidence
transport function
new action graph
```

Then the new action graph creates new memory paths. Those paths create new
objects. Those objects create new transports. This is the induction:

```text
transport function creates next transport functions
```

In HoTT language, this is the project-level induction principle:

```text
given path evidence so far,
construct the next object/function/path family,
then transport the action graph through it.
```

The system should therefore grow by graph-visible proof/evidence, not by hidden
imperative edits.

## Entropy And Reward

Entropy reduction is the practical test for whether an object is useful.

A weak object:

```text
action alone -> many possible next observations
high H(env_output | action)
```

A better object:

```text
current observation + action -> deterministic next output
low or zero H(env_output | obs, action)
```

The main loop is:

```text
observe memory paths
build candidate objects/equalities
glue witnesses
measure coverage and entropy reduction
transport useful objects into action graph
search/compose paths to reward
```

Reward is not magic. Reward is a path endpoint or annotation that becomes more
reachable when the right objects are created.

## Invariants

Keep these invariants from the related older Graphy note
[`Graphy/paths/CONCEPT_01.md`](/Users/mushroom/Documents/Codex/Projects/Graphy/paths/CONCEPT_01.md):

```text
1. Every executable En has a count/bound node.
2. Identical count nodes should be shared unless separate evidence matters.
3. Policy must be explicit or reconstructable.
4. Generation output must be reproducible from inputs + policy.
5. Exact memory compression must not invent paths unless policy says loose.
6. Loose generators must be labeled as loose.
7. Ea means aggregation/path witness; stype or role explains its purpose.
8. Use T/N/M/Bind links before inventing new edge types.
9. Every equality/gluing should preserve enough evidence to replay it.
10. Every object should report coverage, mistakes, and entropy effect.
11. Every new semantic rule has an executable example and test.
12. Every new transformation concept has a square-layout visualization when it
    affects gluing, transport, or materialization.
```

## Immediate Direction

Do not build a huge proof layer first.

Start concrete:

```text
1. Transport $X<loop> over {act1, act2, act3, act4}.
2. Materialize action graphs.
3. Run env and write standard memory paths:
   act -> obs -> rew -> done
4. Build simple objects/equalities over memory.
5. Measure coverage and entropy reduction.
6. Search and compose paths to reward.
```

The library should stay small. The examples should carry the growing language.
