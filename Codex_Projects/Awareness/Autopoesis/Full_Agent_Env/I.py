from Agents import QLearningAgent, Q2LearningAgent
from Patterns2 import find_real_best_pattern, apply_pattern
from Environment import CustomMazeEnv
from utils import create_img_list, image_generator, image_to_graph
from Execution import train, train_multiple_agents, \
    eval_agents, create_n_agents
from itertools import chain, combinations

import matplotlib.pyplot as plt
from vis import plot_graph
import copy
import numpy as np
#np.random.seed(1)


n = 20
images, labels = create_img_list(n, image_generator=image_generator, size=[2, 3])
initG = image_to_graph(images[0, 0], n_classes=2)
env = CustomMazeEnv(initG, images[:n], labels[:n], goal_nodes=['c_0','c_1'])
print(images[0, 0], '\n', images[1, 0], env.labels)

"""
No create a learning structure.
We have images, we need find simple graph patterns, 
that can faster tell to any new agent label of image.

1) construct patterns by agents. And add to pattern list.
2) evaluate patterns. Remove bad or unnescesary patterns.
3) Q?? How to check and rise quality? 
    Check with baseline agent 
4) make harder image example and make pattern of patterns.
5) make all next pixel prediction. 
    For easy construct patterns
"""



#episode_list, reward_list, agent = train(agent, env, episodes=200)
#psc0 = find_real_best_pattern(env, sub_pattern=[])
#print(psc0[:10])




agents_table2 = create_n_agents(Q2LearningAgent, n=10, mem_size=3)
train_multiple_agents(agents_table2, env, episodes=100)
# print('Q2', eval_agents(agents_table2, env, episodes=2))
# print(agents_table2[0]['reward_list'])
# test_func = lambda x: np.mean(x)
# print(test_func(eval_agents(agents_table2, env, episodes=4)), eval_agents(agents_table2, env, episodes=4))
# xx

#for i, a in enumerate(agents_table2):
#    print('--', i)
#    print(a['agent'].qt.q_table)
#___________________Evaluation Q2 agent___________________
from Execution import test_agent
print(agents_table2[0]['agent'].qt.q_table)
print('ta', test_agent(agents_table2[0]['agent'], env, episodes=2, load=True))

agents_table = create_n_agents(QLearningAgent, n=10)
train_multiple_agents(agents_table, env, episodes=100)
#print('Q', eval_agents(agents_table, env, episodes=100))



#train_multiple_agents(agents_table, env, episodes=200)

print(agents_table[0]['reward_list'])

# for agent_dat in enumerate(agents_table):
#     plt.plot(agent_dat[1]['reward_list'], label=f'Agent {agent_dat[0]}')
# plt.legend()
# plt.show()
print('\na\n', agents_table[0]['agent'].qt.q_table)

# _____________state 2 ADD Patters_______________
best_patterns = find_real_best_pattern(env, sub_pattern=[])
# print(best_patterns[:10])
# print('A000')
# print(agents_table[0]['agent'].qt.q_table)
def all_subsets(ss):
    """ Generate all subsets of the input set `ss`. """
    return chain(*map(lambda x: combinations(ss, x), range(0, len(ss) + 1)))

def find_best_set_of_patterns(best_patterns, env):
    best_score = float('-inf')
    best_subset = None
    subset_results = []


    # Generate all possible subsets of patterns
    for subset in all_subsets(best_patterns):
        agents_table = create_n_agents(Q2LearningAgent, n=10, mem_size=2)
        train_multiple_agents(agents_table, env, episodes=40, patterns=subset)
        score = np.mean(eval_agents(agents_table, env, episodes=8, patterns=subset))
        a = agents_table[0]['agent']
        #print(a.print_q_table())
        #print('aaa', score, [p[0] for p in subset], a.qt.q_table['s'], a.qt.q_table['s$tp_0'])
        subset_results.append((subset, score))


        # Check if the current subset has a better score than the current best
        if score > best_score:
            best_score = score
            best_subset = subset

    return best_subset, subset_results

bst_sub_pat, data = find_best_set_of_patterns(best_patterns[:4], env)
print(data, '\nbstsubpat:', bst_sub_pat)
#xx
state = env.reset()
for pattern in best_patterns[:3]:
    apply_pattern(env, pattern[0])



#print(env.G.nodes(data=True))
#plot_graph(env.G)

def find_best_set_of_patterns(env, best_patterns):
    best_patterns[:10]


agents_table2 = copy.deepcopy(agents_table)
agents_table2 = create_n_agents(Q2LearningAgent, n=10, mem_size=3)
# _________test______________
st = env.reset()
print(st)
print(env.step(2), env.reward_node)
print(env.step(2), env.reward_node)
print(env.step(1), env.reward_node)




train_multiple_agents(agents_table2, env, episodes=100, patterns=best_patterns[:3])
# Add system that find best set of patterns.


print(agents_table[0]['reward_list'])

plt.figure(figsize=(10, 5))
n_rows = 2
n_cols = 1
plt.subplot(n_rows, n_cols, 1)
for agent_dat in enumerate(agents_table):
    plt.plot(agent_dat[1]['reward_list'], label=f'0_Agent {agent_dat[0]}')
plt.legend()

plt.subplot(n_rows, n_cols, 2)
for agent_dat in enumerate(agents_table2):
    plt.plot(agent_dat[1]['reward_list'], label=f'Agent {agent_dat[0]}')
plt.legend()
plt.show()

print('A0')
print(agents_table[0]['agent'].qt.q_table)
print('A1')
print(agents_table[1]['agent'].qt.q_table)
print('A2')
print(agents_table2[2]['agent'].qt.q_table)

# _____________state 3 Evaluate Patters_______________

