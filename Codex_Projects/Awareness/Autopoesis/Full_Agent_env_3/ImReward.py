"""
The main reward is just show that agent is alive.
But live could be different. Stable live, reaction on deth
or agressive expantion. Stable life is normaly doing directly to reward.
Reaction on death is going closer to it, going to some addiction.
Agressive expantion is expand all possible ways
to use good imaginable goals to rise reward.
Imaginary Reward Module. We have some states that want to find.
1) Starting from c_1 and c_0 - r1.01 . We just randomly choose state. And this is
preference of agent.
2) We have health state of our agent. Health - is inside parameter of agent.
Add it to Graph. and Accunulate it.
3) Agent can change preferences of states. But the main idea, that agent
reward space is changeable. We add nodes there as Health=100, instead c_0-r1.01
and Health=100 has a complex subgraph inside include c_0 and some other actions and states.
4) This is natural selection of agent and most healthy get more mutation of change reward space.

Aproximation of Reward. Divergence of reward.
Expand time of observation and change reward to sum of all.


Love - it is our fantasy that we need to somebody. BUt if we are really need?
The one partner have one imaginable reward and another try to calibrate it as he understand it.
This is possible to find something new.

Euforia - another different unrelated aspect of brain.

Recursion.
Process A: choose imagine reward node.
Process B: find policy to reach imagine reward node.
Than add reward to A.
"""

import networkx as nx
import graphviz
from collections import defaultdict
import sys
import numpy as np
from copy import deepcopy

class Agent:
    def __init__(self, *args, **kwargs):
        self.G = nx.DiGraph()
        self.last_state = None

        # Graphs and nodes with rewards.
        self.functions = {} # f : pattern
        self.G_func = {} # f : graph
        self.state_of_rewards = {} # f: node reward
        # self.prob = {}
        # self.count_times = {}
        # self.last_component_node = 0
        # self.current_trajectory = []


    def choose_im_reward(self):
        # TODO multiple structure of reward
        # 1) consicuences b->s->c_0
        # 2) parallel c_0 + new path + some other
        # state_of_rewards = []

        pass
        # if list(self.G.nodes) == []:
        #     self.state_of_rewards = {'sign': 's'}
        # else:
        #     node = np.random.choice(list(self.G.nodes))
        #     self.state_of_rewards = self.G.nodes[node]


    def choose_action(self, state):
        # find pass to state_of_rewards
        # if self.G have a path from state to state_of_rewards
        #path = nx.shortest_path(self.G, source=state[0], target=self.state_of_rewards['sign'])
        return np.random.choice(list(state[2].keys()))

    def save(self, state, action, reward, next_state, done=False):
        """
        Create a straight line graph
        """
        if self.last_state is None:
            self.last_state = len(self.G)
            self.G.add_node(self.last_state, sign=state)
        for i, sign in enumerate([action, reward, next_state, done]):
            #f"{i}_{len(self.G)}"
            cur_state = len(self.G)
            self.G.add_node(cur_state, sign=sign)
            self.G.add_edge(self.last_state, cur_state)
            self.last_state = cur_state
        self.last_state = len(self.G) - 2 # next_state

    def update(self):
        pass






if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt
    from Environment_img import GEnv, create_img_list, image_generator
    from Graph_visual import visualise_sign_graph, draw_forest, plot_graph_act_img

    def train(agent, env, episodes=10000, patterns=[]):
        episode_list = []
        reward_list = []
        # Training loop
        r = 0
        for i in range(episodes):  # 1000000):
            # print('qq')#, env.reset())
            state = env.reset()
            done = False
            e = 0

            while not done:
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                # if isinstance(agent, QLearningAgent):
                #    print('eeee', reward, action, state, agent.qt.q_table[state], i)
                # print(state[0], action, reward, done, next_state)
                agent.save(state[0], action, reward, next_state[0], done)
                #agent.update()
                state = next_state
                e += 1
                r += reward
            episode_list.append(e)
            t = int(np.sqrt(episodes))
            if i % 10 == 0: # t
                # print(f'Episode {i}, reward: {np.mean(reward_list[-30:])}, steps: {e}, epsilon: {agent.epsilon}')
                # print(agent.q_table['p_0_0'])
                #if agent.epsilon > 0.1:
                #    agent.epsilon *= 0.95
                reward_list.append(r / 10) # / t)
                r = 0

        return episode_list, reward_list, agent


    # a = Agent()
    # a.choose_im_reward()
    # print(a.G.nodes, a.state_of_rewards)

    np.random.seed(1)
    n = 2
    images, labels = create_img_list(n, image_generator=image_generator, size=[2, 2])
    env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'])
    agent = Agent(4, alpha=0.1, gamma=0.9, epsilon=0.5, mem_size=0)

    #----------- Manually trajectory Test 2x2 np.random.seed(1)
    # k = ('s', 1, 'p_1_0', -0.1, 3, 'p_0_0', -0.1, 3, 'b', -0.1, 1, 'p_0_0', -0.1,5, 'p_1_0', -0.1, 5, 's', -0.1, 2, 'c_0')
    # v = 1.001
    # agent.prob[k] = v
    # agent.count_times[k] = 1
    #------------------------------

    episode_list, reward_list, agent = train(agent, env, episodes=n)
    print(len(agent.G.nodes), agent.G.nodes(data=True))
    for e1, e2 in agent.G.edges():
        if 'G' not in str(e1) and 'G' not in str(e2):
            print(e1, e2, agent.G.nodes[e1]['sign'], agent.G.nodes[e2]['sign'], end=', ')
            if agent.G.nodes[e1]['sign'] == True and isinstance(agent.G.nodes[e1]['sign'], bool):
                print('z:', type(agent.G.nodes[e1]['sign']))

    visualise_sign_graph(agent.G)