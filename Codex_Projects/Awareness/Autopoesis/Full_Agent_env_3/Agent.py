import networkx as nx
import graphviz
from collections import defaultdict
import sys
import numpy as np

def count_graphs(G, count_from=0):
    G_count = defaultdict(int)
    subgraphs = []
    for node in G.nodes:
        if node < count_from:
            continue
        node_sigh = G.nodes[node]['sign']
        if next(G.predecessors(node), None) is None:
            subgraphs.append([node_sigh])
        else:
            subgraphs[-1].append(node_sigh)
    for i, sg in enumerate(subgraphs):
        G_count[tuple(sg)] += 1
    return G_count

def count_prob_gcount(G_count):
    count_r = defaultdict(int)
    count_times = defaultdict(int)
    for k, v in G_count.items():
        count_r[k[:-1]] += v * k[-1]
        count_times[k[:-1]] += v
    prob = {}
    for k, v in count_r.items():
        prob[k] = v / count_times[k]
    return prob, count_times

class Agent:
    def __init__(self, *args, **kwargs):
        self.G = nx.DiGraph()
        self.last_state = None
        self.prob = {}
        self.count_times = {}
        self.last_component_node = 0
        self.current_trajectory = []


    def choose_action(self, state):
        # take best 5 key, values from self.prob by value and choose action from them
        best_trajectorys = sorted(self.prob.items(), key=lambda x: x[1], reverse=True)[:5]
        #print(len(self.G), 'best_trajectorys', best_trajectorys)
        best_trajectorys = [(k, v) for k, v in best_trajectorys if v > 0.99]

        if self.current_trajectory == []:
            self.current_trajectory.extend([state[0],])

        #print(len(self.prob), best_trajectorys)
        #print(state)
        for trajectory in best_trajectorys:
            best_action = [None, -1]
            for possible_action, next_state in state[2].items(): # choose best action.
                possible_trajectory = str(tuple(self.current_trajectory + [possible_action, next_state]))[:-1]
                # [: -1] last breacket
                if possible_trajectory in str(trajectory):
                    best_action = [possible_action, trajectory[-1]]
                #print(best_action, possible_trajectory, trajectory[-1], str(trajectory))
            if best_action[0] is not None: # in case that the trajectory exist in current environment
                return best_action[0]
        return np.random.choice(8)

    def save(self, state, action, reward, next_state, done=False):
        """
        Create a straight line graph
        """
        state_index = self.last_state
        if self.last_state is None:
            state_index = len(self.G.nodes)
        self.G.add_node(state_index, sign=state)
        act_index = len(self.G.nodes)
        self.G.add_node(act_index, sign=action)
        next_state_index = len(self.G.nodes)
        self.G.add_node(next_state_index, sign=next_state)
        reward_index = len(self.G.nodes)
        self.G.add_node(reward_index, sign=reward)
        self.G.add_edge(state_index, act_index)
        self.G.add_edge(act_index, next_state_index)
        self.G.add_edge(next_state_index, reward_index)
        self.last_state = next_state_index


        self.current_trajectory.extend([action, next_state, reward]) # for choose action
        if done:
            #print('done', reward, self.current_trajectory, sorted(self.prob.items(), key=lambda x: x[1], reverse=True)[:5])
            self.last_state = None
            self.current_trajectory = []
            if len(self.G.nodes) > self.last_component_node + 10:
                self.update_prob()





    def update_prob(self):
        count_g = count_graphs(self.G, count_from=self.last_component_node)
        prob, count_times = count_prob_gcount(count_g)
        for k, v in prob.items():
            if k in self.prob:
                sum_reward = self.prob[k] * self.count_times[k] + v * count_times[k]
                sum_samples = self.count_times[k] + count_times[k]
                self.prob[k] = sum_reward / sum_samples
                self.count_times[k] = sum_samples
            else:
                self.prob[k] = v
                self.count_times[k] = count_times[k]
        self.last_component_node = len(self.G.nodes)




if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt
    from Environment_img import GEnv, create_img_list, image_generator
    from Graph_visual import visualise_sign_graph

    def train(agent, env, episodes=10000, patterns=[]):
        episode_list = []
        reward_list = []
        # Training loop
        r = 0
        for i in range(episodes):  # 1000000):
            # print('qq', env.reset())
            state = env.reset()
            done = False
            e = 0

            while not done:
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                # if isinstance(agent, QLearningAgent):
                #    print('eeee', reward, action, state, agent.qt.q_table[state], i)
                #print(state, action, reward, next_state)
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


    np.random.seed(1)
    n = 20
    images, labels = create_img_list(n, image_generator=image_generator, size=[2, 2])
    env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'])
    agent = Agent(4, alpha=0.1, gamma=0.9, epsilon=0.5, mem_size=0)

    #----------- Manually trajectory Test 2x2 np.random.seed(1)
    # k = ('s', 1, 'p_1_0', -0.1, 3, 'p_0_0', -0.1, 3, 'b', -0.1, 1, 'p_0_0', -0.1,5, 'p_1_0', -0.1, 5, 's', -0.1, 2, 'c_0')
    # v = 1.001
    # agent.prob[k] = v
    # agent.count_times[k] = 1
    #------------------------------

    episode_list, reward_list, agent = train(agent, env, episodes=20)
    #from GraphTransform import save_graph
    #save_graph(agent.G, 'test_graph2')

    #print(agent.prob)
    #print(episode_list)
    plt.plot(reward_list)
    plt.show()
    for i in images:
        print(np.argmax(i), end=', ')
    #print(agent.G.nodes(data=True))
    print(len(agent.G.nodes))
    visualise_sign_graph(agent.G)
    count_g = count_graphs(agent.G)

    for k, v in count_prob_gcount(count_g)[0].items():

        #print(v, k, agent.count_times[k], end=', ')
        if v > 0.7:
            print('\nPattern:', v, k, agent.count_times[k])



"""
By random iteration we began get a graph with 100% success like this 

Pattern: 1.001 ('s', 's', 0, 's', -0.1, 0, 's', -0.1, 2, 'c_0')

But problem that this graph just a hard to repeated in random. 

So we need more complicated programm and: 
1. choose and check good solution. If invironment has not known solution, we will go rundomly, but from wich state?
a) From state where we understand that environment has not known solution.
b) From start state, but going rundom immediately from there.
And this problem make a desire to generalize environment without dependence on tracjectory, but on  map of environment.
It is like given a type to trajectory family belong to same map.
And second desire is to teach system to choose random moves even if first known solution is exist. For that reason we
need metalearning - learn how to learn. It is mean remember why we choose this next answer depend on self system state
and get trajectory of self system state, toward to comulative reward of multiple epoch or some level of accuracy.
2. Go to idea that distinkt reinforsment and supervised learning. Try to reduce samples at training study.
And point 2 have contain two main chapters analize (split on smaller components) and hyrarchy (split on subtasks - make a structure)


"""