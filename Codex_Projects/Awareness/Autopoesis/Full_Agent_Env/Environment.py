import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import gym
from gym import spaces
from Patterns import simple_hor, add_pattern
from utils import image_to_graph, create_img_list, image_generator

#---------------------Environment---------------------


class CustomMazeEnv(gym.Env): # TODO: add pattern score and remove mechanic
                             # How many actions are possible from each state? Additional act cost much.
                             # Small action space is good for generalization and resource saving.
                             # Insteed rise bigger hirarchy structure.
    metadata = {'render.modes': ['console']}

    def __init__(self, initG, img_list, labels, start_node='s', n_classes=2,
                 goal_nodes=['c_0', 'c_1'], max_steps=10):
        super(CustomMazeEnv, self).__init__()

        # Define the graph
        self.img_list = img_list
        self.img_shape = img_list[0, 0].shape
        self.labels = labels
        self.G = initG
        self.goal_nodes = goal_nodes
        self.reward_node = goal_nodes[labels[0]]
        self.start_node = start_node
        self.current_node = start_node
        self.max_steps = max_steps
        self.steps = 0
        self.last_pattern_indx = 0
        self.replay_buffer = [] # (reward, [st_path], [act_path])


        # Define action and observation space
        self.action_space = spaces.Discrete(4 + n_classes)  # Assuming up to 30 actions max (move to up to 30 neighbors)
        self.observation_space = spaces.Discrete(2*self.G.number_of_nodes() - 2 * (n_classes + 1))
        #self.action_space = spaces.Discrete(30)  # Up to 10 actions (move to up to 10 neighbors)
        #self.observation_space = spaces.Box(low=0, high=30, shape=(31,), dtype=np.int32)

    def __nij(self, node):
        # return i, j from node name
        return [int(x) for x in node[1:].split('_') if x.isdigit()]

    def input(self, img, label):
        #img = img[0]
        for node in self.G.nodes:
            if self.G.nodes[node]['type'] == 'pixel':
                i, j = self.__nij(node)
                self.G.nodes[node]['sign'] = img[i, j]
            elif self.G.nodes[node]['type'] == 'class':
                self.G.nodes[node]['sign'] = 0
                if node == self.goal_nodes[label]:
                    self.G.nodes[node]['sign'] = 1
                    self.reward_node = self.goal_nodes[label]

    # def propogate_signal(self):
    #     # activate pattern nodes from parents
    #     for node in self.G.nodes:
    #         if self.G.nodes[node]['type'] == 'pattern':
    #             patter_nodes = []
    #             for p in self.G.predecessors(node):
    #                 if self.G.edges[p, node]['type'] == 'propagation':
    #                     patter_nodes.append(self.G.nodes[p]['sign'])
    #             self.G.nodes[node]['sign'] = self.G.nodes[node]['activation'](patter_nodes)

    def reset(self):
        self.current_node = self.start_node
        rand_ind = np.random.randint(0, len(self.img_list))
        self.input(self.img_list[rand_ind, 0], self.labels[rand_ind])
        #self.propogate_signal() # - Debricated -> apply pattern.
        nodes_to_remove = [node for node, attrs in self.G.nodes(data=True) if attrs.get('type') == 'patt']
        self.G.remove_nodes_from(nodes_to_remove)
        self.steps = 0
        self.replay_buffer.append([0, [self.current_node], [], []])
        return self.current_node#, self._next_observation()

    def _next_observation(self):
        obs = self.current_node
        if self.G.nodes[self.current_node]['type'] in ['pixel', 'pattern']:
            if self.G.nodes[self.current_node]['sign'] == 1:
                obs = self.current_node + '*'
        return obs

    def step(self, action):
        #print('ee', action, self.current_node, self.G.nodes[self.current_node]['sign'])
        possible_moves = [self.current_node] + sorted(self.G.neighbors(self.current_node))
        done = False
        reward = -0.01


        if action < len(possible_moves):
            self.current_node = possible_moves[action]
            if self.current_node == self.reward_node:
                done = True
                reward = 5  # Reached goal
            elif self.current_node in self.goal_nodes:
                reward = -1
                done = True
            #else:
            #    reward = -0.1
        else:
            reward = -1 # Invalid action
            done = True
        if self.steps >= self.max_steps:
            done = True
            reward = -1  # Reached max steps
        obs = self._next_observation() # current node is new and observation is new
        self.steps += 1
        #if self.current_node == -2:
        #    print('error', obs, action)
        self.replay_buffer[-1][1].append(obs)
        self.replay_buffer[-1][2].append(action)
        self.replay_buffer[-1][0] += reward
        self.replay_buffer[-1][3].append(reward)

        return obs, reward, done, obs

    def render(self, mode='console'):
        if mode != 'console':
            raise NotImplementedError()
        print(f"Current node: {self.current_node}")

if __name__ == '__main__':
    images = np.array([[0, 0], [0, 1]]).reshape(1, 1, 2, 2)
    labels = [1]
    initG = image_to_graph(images[0, 0], n_classes=2)

    n=2
    env = CustomMazeEnv(initG, images[:n], labels[:n], goal_nodes=['c_0', 'c_1'])
    print(images[0, 0], env.labels)
    # images[0, 0] = np.array([[1,1],[0,0]])
    env.input(images[0, 0], labels[0])
    pattern = nx.DiGraph()
    pattern.add_edges_from([(0, 1)])  # active part
    #add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))


    #___________________Unitests_____________________
    def unitest_img_input(env):
        img = np.random.rand(env.img_shape[0], env.img_shape[1])
        label = np.random.randint(0, 2)
        env.input(img, label)
        assert env.reward_node == env.goal_nodes[label]
        assert (env.G.nodes['c_0']['sign'] == 1) == (label == 0)
        assert (env.G.nodes['c_1']['sign'] == 1) == (label == 1)
        assert env.G.nodes['p_0_0']['sign'] == img[0, 0]
        assert env.G.nodes['p_0_1']['sign'] == img[0, 1]
        assert env.G.nodes['p_1_0']['sign'] == img[1, 0]
        assert env.G.nodes['p_1_1']['sign'] == img[1, 1]
        assert env.G.edges['t_0', 'p_0_0'] == {}
        assert env.G.edges['t_0', 'p_1_1'] == {}
        assert not (('t_1', 'p_0_1') in env.G.edges)
        print('Test pass unitest_img_input')
    unitest_img_input(env)


    def find_reachable_nodes(graph, start_node, end_node):
        graph = graph.copy()
        reachable_from_start = nx.descendants(graph, start_node)
        reachable_from_start.add(start_node)
        reversed_graph = graph.reverse()
        reachable_to_end = nx.descendants(reversed_graph, end_node)
        reachable_to_end.add(end_node)
        nodes_between = reachable_from_start.intersection(reachable_to_end)
        return nodes_between
    print(find_reachable_nodes(env.G, 'p_0_1', 'c_0'))
    nx.draw(env.G, with_labels=True)
    plt.show()


    def env_unitest(env):
        img = np.array([[0,1],[0,0]])
        Gt = image_to_graph(img, n_classes=2)
        env = CustomMazeEnv(Gt, img.reshape(1,1, *img.shape), [1], goal_nodes=['c0', 'c1'])
        print(env.reset(), labels[0])
        print(env.reward_node, env.goal_nodes, env.G.nodes(data=True))
        print(env.step(1))
        print(env.step(1))
        print('Test pass', ('c1', 1, True, 'c1') == env.step(2))

    def env_unitest2(env):
        img = np.array([[0, 1], [0, 0]])
        Gt = image_to_graph(img, n_classes=2)
        env = CustomMazeEnv(Gt, img.reshape(1,1, *img.shape), [1], goal_nodes=['c0', 'c1'])
        print(env.reset(), labels[0])
        print(env.reward_node, env.goal_nodes, env.G.nodes(data=True))
        print(env.step(1)) # To transition node
        #print(env.current_node)
        print(env.step(1)) # To 0_0 node
        print(env.step(4))
        print('Test pass', ('c1', 1, True, 'c1') == env.step(2))

    env_unitest(env)
    env_unitest2(env)

    #___________________Test with agent_____________________
    #env = DummyVecEnv([lambda: env])
    n=200
    images, labels = create_img_list(n, image_generator=image_generator)
    initG = image_to_graph(images[0, 0], n_classes=2)
    env = CustomMazeEnv(initG, images[:n], labels[:n], goal_nodes=['c_0','c_1'])
    #add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
    #env.propogate_signal()

    print(env.G.nodes(data=True))

    def unitest_propogate_signal(env):
        img = np.array([[0, 0], [0, 1]])
        Gt = image_to_graph(img, n_classes=2)
        env = CustomMazeEnv(Gt, img.reshape(1,1, *img.shape), [1], goal_nodes=['c0', 'c1'])
        add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
        env.propogate_signal()
        assert env.G.nodes['q_0']['sign'] == 0
        assert env.G.nodes['q_1']['sign'] == 1

    unitest_propogate_signal(env)
