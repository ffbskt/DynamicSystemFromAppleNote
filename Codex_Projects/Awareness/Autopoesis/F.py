"""
Experiment 3: MNIST to Graph Conversion and Graph Navigation
This module implements conversion of images (MNIST or synthetic) to graph structures
and provides a reinforcement learning environment for graph navigation.

The main concept is to transform image classification into a graph traversal problem,
where an agent must navigate from a start node to the correct class node.
"""

import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import gym
from gym import spaces
from Test_RL import QLearningAgent


def image_generator(size=[2, 2]):
    """
    Generates a simple binary image with a single 1 in one row.
    
    Args:
        size (list): Size of the image [height, width]. Default is [2, 2].
    
    Returns:
        tuple: (image array, label)
            - image: numpy array of shape size with a single 1
            - label: random integer (0 or 1)
    """
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    image[label, np.random.randint(0, size[1])] = 1
    return image, label

def hard_image_generator(size=[2, 2]):
    """
    Generates more complex binary images with patterns based on the label.
    For label 1, adds an additional 1 either horizontally or vertically adjacent.
    
    Args:
        size (list): Size of the image [height, width]. Default is [2, 2].
    
    Returns:
        tuple: (image array, label)
            - image: numpy array of shape (1,1,height,width)
            - label: random integer (0 or 1)
    """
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

def create_img_list(n, image_generator=image_generator):
    """
    Creates a batch of images and their labels using the specified generator.
    
    Args:
        n (int): Number of images to generate
        image_generator (function): Function to generate individual images
    
    Returns:
        tuple: (images, labels)
            - images: numpy array of shape (n, 1, height, width)
            - labels: torch tensor of shape (n,) containing labels
    """
    img_list = np.zeros((n, 1, 2, 2))
    label_list = []
    for i in range(n):
        img, label = image_generator()
        img_list[i] = img
        label_list.append(label)
    return img_list, torch.tensor(label_list, dtype=torch.long)


# _____________________MNIST________________
# Define a transform to normalize the data
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((0.5,), (0.5,))])

# # Download and load the training data
# trainset = datasets.MNIST('~/.pytorch/MNIST_data/', download=True, train=True, transform=transform)
# trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
#
# dataiter = iter(trainloader)
# images, labels = next(dataiter)

# _____________________Random images________________
images, labels = create_img_list(100, image_generator)


#print(images[0,0])

def image_to_graph2(image, n_classes=2):
    """
    Converts an image to a directed graph using numeric node IDs.
    Creates a graph with start, transition, pixel, and label nodes.
    
    Args:
        image (numpy.array): Input image
        n_classes (int): Number of class nodes to create
    
    Returns:
        networkx.DiGraph: Directed graph representing the image
    """
    G = nx.DiGraph()
    G.add_node(0, type='start', sign=0)
    n_nodes = 1  # image.shape[0] * image.shape[1] + 1
    last_transition_node = 0
    def node_number(i, j, n_nodes=n_nodes):
        l = image.shape[0]
        return n_nodes + i * l + j + 1
    if images.shape[0] > 4 + n_classes:
        # add transision node from start to diagonal:
        for i in range(images.shape[0] // (4 + n_classes) + 1):
            G.add_node(i + 1, type='transition', sign=0)
            n_nodes += 1
            G.add_edge(0, i + 1)
        last_transition_node = n_nodes
    for l in range(n_nodes, n_nodes + n_classes):
        G.add_node(l, type='label', sign=0)
    n_nodes += n_classes
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            G.add_node(node_number(i, j), type='pixel', sign=int(image[i, j]))
            if i > 0:
                G.add_edge(node_number(i-1, j), node_number(i, j))
            if j > 0:
                G.add_edge(node_number(i, j-1), node_number(i, j))
            if i > 0 and j > 0:
                G.add_edge(node_number(i-1, j-1), node_number(i, j))
            for lab_node in range(last_transition_node, n_nodes): # connect each pixel to all label nodes
                G.add_edge(node_number(i, j), lab_node)
            # add start node
            if i == j:
                trans_node = (i + 1) // last_transition_node
                G.add_edge(trans_node, node_number(i,j))

    return G

def image_to_graph(image, n_classes=2):
    """
    Converts an image to a directed graph using named nodes.
    Similar to image_to_graph2 but uses more readable node names.
    
    Args:
        image (numpy.array): Input image
        n_classes (int): Number of class nodes to create
    
    Returns:
        networkx.DiGraph: Directed graph with named nodes
    """
    G = nx.DiGraph()
    G.add_node('s', type='start', sign=0)

    height, width = image.shape[:2]
    n_pixels = height * width
    n_transition_nodes = (height // 4) + 1  # Adjust based on your criteria

    # Add transition nodes and connect to start
    for i in range(n_transition_nodes):
        trans_node_id = f't_{i}'
        G.add_node(trans_node_id, type='transition', sign=0)
        G.add_edge('s', trans_node_id)

    # Add class nodes
    for i in range(n_classes):
        class_node_id = f'c_{i}'
        G.add_node(class_node_id, type='class', sign=0)

    # Add pixel nodes, connect to class nodes, and handle diagonal connections
    for i in range(height):
        for j in range(width):
            pixel_node_id = f'p_{i}_{j}'
            G.add_node(pixel_node_id, type='pixel', sign=int(image[i, j]))
            # Connect each pixel to all class nodes
            for k in range(n_classes):
                G.add_edge(pixel_node_id, f'c_{k}')
            # Connect to diagonal pixel if within bounds
            if i > 0:
                G.add_edge(f'p_{i - 1}_{j}', pixel_node_id)
            if j > 0:
                G.add_edge(f'p_{i}_{j - 1}', pixel_node_id)
            if i > 0 and j > 0:
                G.add_edge(f'p_{i - 1}_{j - 1}', pixel_node_id)
            # Connect transition node to diagonal pixels based on some criteria
            if i == j:  # Example criteria, adjust as needed
                trans_node_id = f't_{min(i // 4, n_transition_nodes - 1)}'  # Adjust based on your criteria
                G.add_edge(trans_node_id, pixel_node_id)

    return G


Gt = image_to_graph(images[0, 0], n_classes=2)
print(Gt.number_of_nodes(), Gt.nodes(data=True))
#nx.draw(Gt, with_labels=True)
#plt.show()
#x

def create_G_list(images):
    """
    Converts a list of images to a list of graphs.
    
    Args:
        images (numpy.array): Array of images
    
    Returns:
        list: List of networkx.DiGraph objects
    """
    G_list = []
    for image in images:
        G_list.append(image_to_graph(image[0]))
    return G_list

#nx.draw(G, with_labels=True)
#plt.show()

#______________________Agent_____________________

class CustomMazeEnv(gym.Env):
    """
    A Gym environment for reinforcement learning on graph structures.
    The agent navigates from a start node to the correct class node.
    
    Args:
        initG (networkx.DiGraph): Initial graph structure
        img_list (numpy.array): List of images
        labels (list): List of corresponding labels
        start_node (str): Starting node ID
        n_classes (int): Number of classes
        goal_nodes (list): List of possible goal nodes
        max_steps (int): Maximum number of steps per episode
    """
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

    def propogate_signal(self):
        # activate pattern nodes from parents
        for node in self.G.nodes:
            if self.G.nodes[node]['type'] == 'pattern':
                patter_nodes = []
                for p in self.G.predecessors(node):
                    if self.G.edges[p, node]['type'] == 'propagation':
                        patter_nodes.append(self.G.nodes[p]['sign'])
                self.G.nodes[node]['sign'] = self.G.nodes[node]['activation'](patter_nodes)

    def reset(self):
        self.current_node = self.start_node
        rand_ind = np.random.randint(0, len(self.img_list))
        self.input(self.img_list[rand_ind, 0], self.labels[rand_ind])
        self.propogate_signal()
        self.steps = 0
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
            #print('current_node', self.current_node, self.reward_node, self.current_node in self.goal_nodes, self.current_node == self.reward_node, self.labels[0])
            #print(G.nodes(data=True), self.reward_node)
            if self.current_node == self.reward_node:
                done = True
                reward = 5  # Reached goal
            elif self.current_node in self.goal_nodes:
                reward = -1
        else:
            reward = -0.1
            done = True
        if self.steps >= self.max_steps:
            done = True
            reward = -1  # Reached max steps
        obs = self._next_observation() # current node is new and observation is new
        self.steps += 1
        #if self.current_node == -2:
        #    print('error', obs, action)

        return obs, reward, done, obs

    def render(self, mode='console'):
        if mode != 'console':
            raise NotImplementedError()
        print(f"Current node: {self.current_node}")


#_________________Add patterns layer____________________
pattern = nx.DiGraph()
pattern.add_edges_from([(0,1)]) # active part

def horisontal_path(G, subgraph):
    # horisontal path in image
    reverse_sub = {v: k for k, v in subgraph.items()}
    if G.nodes[reverse_sub[0]]['type'] == 'pixel' and G.nodes[reverse_sub[1]]['type'] == 'pixel':
        i0, j0 = reverse_sub[0].split('_')[1:]
        i1, j1 = reverse_sub[1].split('_')[1:]
        if i0 == i1 and int(j0) + 1 == int(j1):
            return True
    return False

def simple_hor(n1, n2):
    try:
        i0, j0 = n1.split('_')[1:]
        i1, j1 = n2.split('_')[1:]
        if i0 == i1 and int(j0) + 1 == int(j1):
            return True
    except:
        pass
    return False


def add_pattern(env, pattern, rule, activation=lambda x: np.all(x)):
    # find isomorphic subgraph in env.G
    # if found apply rule
    G = env.G
    if 'tp_0' not in G.nodes:
        G.add_node('tp_0', type='transition', sign=0)
        G.add_edge('s', 'tp_0')
    iso = nx.algorithms.isomorphism.GraphMatcher(G, pattern)
    iso = list(iso.subgraph_isomorphisms_iter())
    for subgraph in iso:
        if rule(*list(subgraph.keys())):
            head_node = f"q_{env.last_pattern_indx}"
            env.last_pattern_indx += 1
            G.add_node(head_node, type='pattern', sign=0, activation=activation)
            G.add_edge(list(subgraph.keys())[0], head_node, type='propagation')
            G.add_edge(list(subgraph.keys())[1], head_node, type='propagation')
            G.add_edge('tp_0', head_node, type='path')
            for node in G.nodes:
                if G.nodes[node]['type'] == 'class':
                    G.add_edge(head_node, node)




# Example usage

n=2

initG = image_to_graph(images[0, 0], n_classes=2)
env = CustomMazeEnv(initG, images[:n], [l.item() for l in labels][:n], goal_nodes=['c_0','c_1'])
print(images[0, 0], env.labels)
#images[0, 0] = np.array([[1,1],[0,0]])
env.input(images[0, 0], labels[0])
#add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.all(x)))
add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
#propogate_signal(env)
print(env.G.nodes(data=True))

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
#nx.draw(env.G, with_labels=True)
#plt.show()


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
env = CustomMazeEnv(initG, images[:n], [l.item() for l in labels][:n], goal_nodes=['c_0','c_1'])
add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
env.propogate_signal()

agent = QLearningAgent(env.action_space.n, alpha=0.1, gamma=0.9, epsilon=0.5)


print('qt', len(agent.q_table),  agent.q_table['p_0_0'].shape[0])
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


episode_list = []
reward_list = []
# Training loop
r = 0
for i in range(1000):#1000000):
    #print('qq', env.reset())
    state = env.reset()

    done = False
    e = 0

    while not done:
        action = agent.choose_action(state)
        #print('eeee', action, state)
        #action = action[0]
        next_state, reward, done, info = env.step(action)
        #print(state, action, reward, next_state)
        agent.update(state, action, reward, next_state)
        state = next_state
        e += 1
        r += reward


    episode_list.append(e)


    if i % 100 == 0:
        print(f'Episode {i/10}, reward: {np.mean(reward_list[-30:])}, steps: {e}, epsilon: {agent.epsilon}')
        print(agent.q_table['p_0_0'])
        if agent.epsilon > 0.1:
            agent.epsilon *= 0.95
        reward_list.append(r/100)
        r = 0

    #total_penalties += penalties


def test_agent(env_cls, agent):
    imgs, labels = create_img_list(10, image_generator=image_generator)
    env = env_cls(image_to_graph(imgs[0, 0], n_classes=2), imgs, labels, goal_nodes=['c_0', 'c_1'])
    add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
    reward_list = []
    agent.epsilon = 0
    for i in range(10):
        obs = env.reset()
        done = False
        print('_________new_game_________', env.reward_node, env.G.nodes(data=True))
        r = 0
        while not done:
            action = agent.choose_action(obs)
            obs, reward, done, info = env.step(action)
            print(f"action: {action}, reward: {reward}, obs: {obs}")
            r = int(reward == 5)
        reward_list.append(r)
    print(f"Test average reward: {np.mean(reward_list)}")

test_agent(CustomMazeEnv, agent)
# After training, you can evaluate the agent's performance
print("Training finished.\n")


#print(f"Results after {episodes} episodes:")
print(f"Average timesteps per episode: {np.mean(episode_list)}")
#print(f"Average penalties per episode: {total_penalties / episodes}")
print(f"Average reward per episode: {np.mean(reward_list[-600:])}")

plt.plot(reward_list)
plt.show()

agent.print_q_table(env)
agent.show_q_table()

"""
Problem that agent can't move to p0_0 and then to p0_1 - because in p01 it will not remember that already
been at p00 and it is empty too, so next step will return to p00 and infinite loop, that solve by move to p00 to c1
immediately. 
To solve this is possible convolution layer, or have a second agent internal state that 
save all visited nodes - equal to attention, because we will save not full trajectory but 
find only most important nodes to save.
"""