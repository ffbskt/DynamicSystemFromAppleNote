"""
0) Choose action: Random choice or choose with weights.
1) Which agent is better consider mem_size  0, 1, 2, 3?
2) Which agent is better with patterns?
-- depricated 3) which team of agents are better?
4) The same on different type of images.
"""
from Agents import QLearningAgent, Q2LearningAgent, QNLearningAgent
from Patterns2 import find_real_best_pattern, apply_pattern
from Environment import CustomMazeEnv
from utils import create_img_list, image_generator, image_to_graph
from Execution import train, train_multiple_agents, \
    eval_agents, create_n_agents
import matplotlib.pyplot as plt
from vis import plot_graph
import copy
import numpy as np
#np.random.seed(1)

n = 20
images, labels = create_img_list(n, image_generator=image_generator, size=[2, 8])
initG = image_to_graph(images[0, 0], n_classes=2)
env = CustomMazeEnv(initG, images[:n], labels[:n], goal_nodes=['c_0','c_1'])

#________________________Test 0________________________
#1) Which agent a better norm_rand=bool(i<4) and how many steps do we need?
def test_0():
    meta_results = {key:{} for key in range(8)}
    for n_steps in [10, 20, 30, 50, 100, 200]:
        for i in range(8):
            agents_table = create_n_agents(QLearningAgent,
                                           action_space=env.action_space.n,
                                           norm_rand=bool(i<4),
                                           n=20)
            train_multiple_agents(agents_table, env, episodes=n_steps)
            rew_val = eval_agents(agents_table, env, episodes=20)
            meta_results[i][n_steps] = np.mean(rew_val)
            #if n_steps in [200, 1000]: print(i, n_steps, rew_val, agents_table[0]['agent'].qt.q_table)
    return meta_results

#________________________Test 1________________________
def test_1():
    meta_results = {key:{} for key in range(6)}
    for n_steps in [10, 20, 30, 50, 100, 200, 400]:
        for i in range(5):
            agents_table = create_n_agents(Q2LearningAgent,
                                           action_space=env.action_space.n,
                                           #norm_rand=bool(i<2),
                                           mem_size=i,
                                           n=20)
            #print(agents_table[0]['agent'].mem_size)
            train_multiple_agents(agents_table, env, episodes=n_steps)
            rew_val = eval_agents(agents_table, env, episodes=20)
            meta_results[i][n_steps] = np.mean(rew_val)

        # Create a composite agent
        agents_table = create_n_agents(QNLearningAgent,
                                       action_space=env.action_space.n,
                                       # norm_rand=bool(i<2),
                                       #mem_size=i,
                                       n=20)
        train_multiple_agents(agents_table, env, episodes=n_steps)
        rew_val = eval_agents(agents_table, env, episodes=20)
        meta_results[5][n_steps] = np.mean(rew_val)
    return meta_results

#_________________________ Test 2_____________________________________
# 2) Which agent better with patterns?

def test_2():
    agents_table = create_n_agents(Q2LearningAgent, n=10, mem_size=2)
    train_multiple_agents(agents_table, env, episodes=400)
    best_patterns = find_real_best_pattern(env, sub_pattern=[])
    meta_results = {key: {} for key in range(5)}
    for n_steps in [10, 20, 30, 50, 100, 200, 400]:
        for i in range(5):
            agents_table = create_n_agents(Q2LearningAgent,
                                           action_space=env.action_space.n,
                                           norm_rand=True,#bool(i > 2),
                                           mem_size=i,
                                           n=20)
            # print(agents_table[0]['agent'].mem_size)
            train_multiple_agents(agents_table, env, episodes=n_steps, patterns=best_patterns[:3])
            rew_val = eval_agents(agents_table, env, episodes=20, patterns=best_patterns[:3])
            meta_results[i][n_steps] = np.mean(rew_val)
            # if n_steps in [200, 1000]: print(i, n_steps, rew_val, agents_table[0]['agent'].qt.q_table)
    return meta_results

#______________Test 3________________________________
# 3) which team of agents are better?



def plot_meta_results(meta_results):
    for a in meta_results:
        line = []
        x_line = []
        for n_st in meta_results[a]:
            line.append(meta_results[a][n_st])
            x_line.append(n_st)
        plt.plot(x_line, line, label=f'agent_{a}')
    plt.legend()
    plt.show()


meta_results = test_1()
plot_meta_results(meta_results)