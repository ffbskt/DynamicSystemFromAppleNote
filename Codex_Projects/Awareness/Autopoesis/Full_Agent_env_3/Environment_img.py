import numpy as np
import networkx as nx
import gym
from Graph_visual import visualize_graph, plot_graph_img


class GEnv(gym.Env): # TODO: add pattern score and remove mechanic
# How many actions are possible from each state? Additional act cost much.
# Small action space is good for generalization and resource saving.
# Insteed rise bigger hirarchy structure.
    metadata = {'render.modes': ['console']}

    def __init__(self, DataX, labelsY, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'],
                 max_steps=10, obs_back_size=1, obs_forward_size=1):
        super(GEnv, self).__init__()
        self.dataX = DataX
        self.dataY = labelsY # it is possible None for evaluation
        self.start_node = start_node
        self.current_node = start_node
        self.goal_nodes = goal_nodes
        self.max_steps = max_steps
        self.obs_back_size = obs_back_size
        self.obs_forward_size = obs_forward_size
        self.n_classes = n_classes
        self.steps = 0
        self.done = False
        #self.G = self.img2graph(DataX[0])

    def img2graph(self, img):
        img = img[0]
        # Define the graph
        G = nx.DiGraph()
        height, width = img.shape
        G.add_node('s')
        G.add_node('b')
        for iv in range(img.shape[0]):
            G.add_node(f'{iv}i')
            for jv in range(img.shape[1]):
                G.add_node(f'{jv}j')
                G.add_node(f'p_{iv}_{jv}')
                G.add_edge(f'p_{iv}_{jv}', f'{iv}i')
                G.add_edge(f'{iv}i', f'p_{iv}_{jv}')
                G.add_edge(f'p_{iv}_{jv}', f'{jv}j')
                G.add_edge(f'{jv}j', f'p_{iv}_{jv}')
                if img[iv, jv] == 1:
                    G.add_edge(f'p_{iv}_{jv}', 'b')
                    G.add_edge('b', f'p_{iv}_{jv}')
                if iv > 0:
                    G.add_edge(f'p_{iv-1}_{jv}', f'p_{iv}_{jv}')
                    G.add_edge(f'p_{iv}_{jv}', f'p_{iv-1}_{jv}')
                if jv > 0:
                    G.add_edge(f'p_{iv}_{jv-1}', f'p_{iv}_{jv}')
                    G.add_edge(f'p_{iv}_{jv}', f'p_{iv}_{jv-1}')
                if iv > 0 and jv > 0:
                    G.add_edge(f'p_{iv-1}_{jv-1}', f'p_{iv}_{jv}')
                    #G.add_edge(f'p_{iv}_{jv}', f'p_{iv-1}_{jv-1}')
        G.add_edge('s', f'p_1_0')
        G.add_edge(f'p_1_0', 's')
        for i in range(self.n_classes):
            G.add_node(f'c_{i}', type='class', sign=0)
            G.add_edge(self.start_node, f'c_{i}', type='propagation')
        # print('ig:', G.edges())
        return G

    def reset(self, cur_picture=None):
        if cur_picture is None:
            cur_picture = np.random.randint(len(self.dataX))
        #print(f'picture {cur_picture} with label {self.dataY[cur_picture]}')
        self.G = self.img2graph(self.dataX[cur_picture])
        self.reward_node = self.goal_nodes[self.dataY[cur_picture]]
        self.current_node = self.start_node
        self.steps = 0
        self.done = False
        self._get_observation() # to check possible actions
        return self._get_observation()


    def step(self, action):
        # Execute one time step within the environment
        # return (simple_state, full_observation, action_state) reward, done, info
        assert not self.done, f"Need reset() done->False {self.done}"
        self._take_action(action)
        self.steps += 1
        reward = self._get_reward()
        self.done = self._is_done()
        #obs = self._get_observation()
        #print(obs)
        #if self.done:
        #    return ('d', {'back': {0: {self.current_node}}, 'forward': {}}, None), reward, self.done, {}
        obs = self._get_observation()
        return obs, reward, self.done, {}

    def _take_action(self, action):
        if action not in self.cur_possible_actions:
            self.current_node = 'ob'
        else:
            self.current_node = self.cur_possible_actions[action]

    def _get_reward(self):
        if self.current_node in self.goal_nodes:
            if self.current_node == self.reward_node:
                return 1.01
            return -0.95
        elif self.current_node == 'ob':
            return -1.0
        else:
            return -0.01

    def _is_done(self):
        if self.current_node == 'ob':
            return True
        if self.current_node in self.goal_nodes:
            return True
        if self.steps >= self.max_steps:
            return True
        return False

    def _get_observation(self):
        if self.current_node == 'ob':
            self.cur_possible_actions = None
            self.vision = {'back': {0: {self.current_node}}, 'forward': {}}
            return self.current_node, self.vision, self.cur_possible_actions
        self.cur_possible_actions = {0: self.current_node}
        self.cur_possible_actions.update({i+1: node for i, node in enumerate(self.G.neighbors(self.current_node))})
        self.vision = self._get_vision()
        return self.current_node, self.vision, self.cur_possible_actions # second is optional


    def _get_vision(self):
        # get vision from current node - nodes from history and future
        vision = {}
        vision['back'] = find_ancestors_up_to_n(self.G, self.current_node, self.obs_back_size)
        vision['forward'] = find_descendants_up_to_n(self.G, self.current_node, self.obs_forward_size)
        return vision


def find_ancestors_up_to_n(digraph, cur_node, n):
    ancestors_by_generation = {0: {cur_node}}
    current_generation = {cur_node}

    for i in range(1, n + 1):
        next_generation = set()
        for node in current_generation:
            next_generation.update(digraph.predecessors(node))
        ancestors_by_generation[i] = next_generation
        current_generation = next_generation

    return ancestors_by_generation


def find_descendants_up_to_n(digraph, cur_node, n):
    descendants_by_generation = {}
    current_generation = {cur_node}

    for i in range(1, n + 1):
        next_generation = set()
        for node in current_generation:
            next_generation.update(digraph.successors(node))
        descendants_by_generation[i] = next_generation
        current_generation = next_generation

    return descendants_by_generation

def image_generator(size=[2, 2]):
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    image[label, np.random.randint(0, size[1])] = 1
    return image, label

def hard_image_generator(size=[2, 2]):
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    x = np.random.randint(0, 2)
    y = np.random.randint(0, 2)
    image[x, y] = 1
    if label == 1:
        if np.random.rand() > 0.5:
            image[x, 1-y] = 1
        else:
            image[1-x, y] = 1
    return image.reshape(1,1,size[0],size[1]), label

def create_img_list(n, image_generator=image_generator, size=[2, 2]):
    img_list = np.zeros((n, 1, *size))
    label_list = []
    for i in range(n):
        img, label = image_generator(size)
        img_list[i] = img
        label_list.append(label)
    return img_list, label_list


#___________________Test with agent_____________________
if __name__ == '__main__':
    #print(np.array([[0,1],[2,3]])[0,1] )
    np.random.seed(0)
    n=5
    images, labels = create_img_list(n, image_generator=image_generator, size=[2, 1])

    #_______MNIST_______
    # from mnist import load_mnist, get_samples, plot_example, downsample
    #
    # X_train, X_test, y_train, y_test = load_mnist(1000, split=0.25, transform_binary=True)
    # X_train, y_train = get_samples(X_train, y_train, samples=[0, 1])
    # print(X_train.shape, X_train[0][320:324])
    # plot_example(X_train, y_train)
    # images, labels = X_train[:n].reshape(n, 1, 28, 28), y_train[:n]
    # images = downsample(images, k_compression=4)

    #___________________
    env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'],
                 max_steps=10, obs_back_size=1, obs_forward_size=1)
    env.reset()
    env.current_node = 'p_1_0'
    print(env.reward_node, env._get_observation())
    # Action of p10 | c0: {0: 'p_1_0', 1: '1i', 2: '0j', 3: 'p_0_0', 4: 's'}
    visualize_graph(env.G)
    plot_graph_img(env.G)
    env.reset(1)
    print(env.reward_node)
    # moves win for P_1_1
    print(env.step(1))
    # Action of p10 | c1: {0: 'p_1_0', 1: '1i', 2: '0j', 3: 'b', 4: 'p_0_0', 5: 's'}
    # You can see difference between c1, c0 in p actions.
    print(env.step(3))
    print(env.step(1))
    print(env.step(5))
    print(env.step(3))
    env.reset()
    a = 'p_1_0' #'c_0'
    env.current_node = a
    print(f'obs from {a}', env._get_observation())
    print(env.step(1))
    print(env.step(4))
