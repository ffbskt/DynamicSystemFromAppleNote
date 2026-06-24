import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import time

seq = 'abcabc'
np.random.seed(4)

def timer(func):
    """
    A decorator that prints the execution time of the function it wraps.
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()  # Record the start time
        result = func(*args, **kwargs)  # Call the function
        end_time = time.time()  # Record the end time
        print(f"{func.__name__} executed in {end_time - start_time:.4f} seconds.")
        return result
    return wrapper

def activation_function(x, treshold=0.5):
    return x if x > treshold else 0

def g_input(G, agents=[], nodes=[]): # signal is list of signals or agents.
    for node, agent in zip(nodes, agents):
        G.nodes[node]['signal'].append(agent)
        agent.path.append(node)
        agent.position = node

class Agent:
    id_counter = 0
    def __init__(self, position):
        self.id = Agent.id_counter
        Agent.id_counter += 1
        self.position = position
        self.path = [position]

    def move(self, G):
        # Get the neighbors of the current position
        neighbors = list(G.neighbors(self.position))
        # Include the current position as a staying option
        neighbors.append(self.position)
        # Randomly choose a neighbor or stay in the current position
        self.position = np.random.choice(neighbors)
        self.path.append(self.position)

G = nx.Graph()
for n in range(3):
    G.add_node(n, signal=[], activation=activation_function, potential=np.random.choice([0.3]))

G.add_edge(0, 1, weight=0.1)
G.add_edge(0, 2, weight=0.1)
G.add_edge(0, 3, weight=0.1)
G.add_edge(1, 2, weight=0.1)
G.add_edge(2, 3, weight=0.1)

def create_agents(n, G, position=None):
    if isinstance(position, int):
        return [Agent(position) for _ in range(n)]
    elif isinstance(position, list):
        return [Agent(p) for p in position]
    return [Agent(None) for _ in range(n)]

def move_agents(agents, G, n=1):
    for _ in range(n):
        for agent in agents:
            agent.move(G)

def get_position_stats(agents):
    path_len = len(agents[0].path)
    node_signal = np.zeros((path_len, len(G.nodes)))
    for node in G.nodes:
        for i in range(path_len):
            node_signal[i, node] = np.sum([agent.path[i] == node for agent in agents])

    return node_signal

def plot_signals(node_signal):
    # create n figures for each node in graph and make separete plot with label
    figure, axes = plt.subplots(len(G.nodes), 1, figsize=(10, 10))
    for i, ax in enumerate(axes):
        ax.plot(node_signal[:, i])
        ax.set_title(f'Node {i}')
    plt.show()


agents = create_agents(10, G)
g_input(G, agents, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
move_agents(agents, G, 200)
node_signal = get_position_stats(agents)
print(np.mean(node_signal, axis=0))
plot_signals(node_signal)
