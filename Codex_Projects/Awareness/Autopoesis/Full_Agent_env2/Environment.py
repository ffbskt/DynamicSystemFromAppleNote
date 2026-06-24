import numpy as np
import networkx as nx
import gym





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
        G.add_node(self.start_node, type='start', sign=0)
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                G.add_node(f'p_{i}_{j}', type='pixel', sign=img[i, j])
                G.add_edge(f'p_{i}_{j}', self.start_node, type='propagation')
                if i == j: # from start node we can move to any diagonal node
                    G.add_edge(self.start_node, f'p_{i}_{j}', type='propagation')
                if i > 0:
                    G.add_edge(f'p_{i-1}_{j}', f'p_{i}_{j}', type='propagation')
                if j > 0:
                    G.add_edge(f'p_{i}_{j-1}', f'p_{i}_{j}', type='propagation')
                if i > 0 and j > 0:
                    G.add_edge(f'p_{i-1}_{j-1}', f'p_{i}_{j}', type='propagation')

        for i in range(self.n_classes):
            G.add_node(f'c_{i}', type='class', sign=0)
            G.add_edge(self.start_node, f'c_{i}', type='propagation')
        return G

    def reset(self):
        cur_picture = np.random.randint(len(self.dataX))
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
        if self.done:
            return ('d', {'back': {0: {self.current_node}}, 'forward': {}}, None), reward, self.done, {}
        obs = self._get_observation()
        return obs, reward, self.done, {}

    def _take_action(self, action):
        if action not in self.cur_possible_actions:
            self.current_node = 'out_of_bounds'
        else:
            self.current_node = self.cur_possible_actions[action]

    def _get_reward(self):
        if self.current_node in self.goal_nodes:
            if self.current_node == self.reward_node:
                return 1.001
            return -0.95
        elif self.current_node == 'out_of_bounds':
            return -1
        else:
            return -0.1

    def _is_done(self):
        if self.current_node == 'out_of_bounds':
            return True
        if self.current_node in self.goal_nodes:
            return True
        if self.steps >= self.max_steps:
            return True
        return False

    def _get_observation(self):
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
    n=200
    images, labels = create_img_list(n, image_generator=image_generator, size=[2, 2])
    env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'],
                 max_steps=10, obs_back_size=1, obs_forward_size=1)
    print(env.reset())
    print(env.step(3))
    env.reset()
    a = 'p_1_1' #'c_0'
    env.current_node = a
    print(f'obs from {a}', env._get_observation())
    print(env.step(1))
    print(env.step(4))
