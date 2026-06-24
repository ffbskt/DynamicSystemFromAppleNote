import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import time

seq = 'abcde'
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

def seq_to_one_hot(seq):
    one_hot = np.zeros((len(seq), len(set(seq))))
    for i, s in enumerate(seq):
        one_hot[i, ord(s) - ord('a')] = 1
    return one_hot

one_hot_seq = seq_to_one_hot(seq)

def create_xy_samples(one_hot_seq, n=3, noise=0.1):
    x = []
    y = []
    j = 0
    while j < n:
        i = j % (len(one_hot_seq) - 1)
        x.append(one_hot_seq[i] + np.random.rand(1, len(one_hot_seq[i])) * noise)
        y.append(one_hot_seq[i+1])
        j += 1
    return np.array(x), np.array(y)


def score_function(x, y, f):
    score = []
    for i in range(len(x)):
        score.append(np.sum(np.abs(f(x[i]) - y[i])))
    return np.mean(score)

def activation_function(x, treshold=0.5):
    return x if x > treshold else 0

def create_random_graph(n=8):
    G = nx.Graph()
    nodes = list(range(n))  # + list(string.ascii_lowercase[:8])
    for node in nodes:
        G.add_node(node, signal=0, activation=activation_function, treshold=np.random.choice([0.3]))

    # Add edges between all pairs of nodes with random weights
    d = set()
    for node1 in nodes:
        for node2 in nodes:
            if (node1, node2) in d or (node2, node1) in d:
                continue
            # Ensure each pair is considered only once
            d.add((node1, node2))
            G.add_edge(node1, node2, weight=np.random.choice([0, 1]))

    return G

def create_peaces_base():
    G = nx.Graph()
    nodes = list(range(8))
    for node in nodes:
        G.add_node(node, signal=0, activation=activation_function, treshold=np.random.choice([0.3]))
    return G

def create_random_graph2(n=8):
    G = nx.Graph()
    nodes = list(range(n))  # + list(string.ascii_lowercase[:8])
    for node in nodes:
        G.add_node(node, signal=0, activation=activation_function, treshold=np.random.choice([0.3]))


def propagate_signal(G, input):
    # Set the initial signal
    #print(input)
    queue = []
    for i, v in enumerate(input):
        G.nodes[i]['signal'] = v
        queue.append(i)
    #print(queue)

    # Create a queue of nodes to visit
    visited = set()


    # Propagate the signal through the graph
    while queue:
        current_node = queue.pop(0)
        visited.add(current_node)

        for neighbor in G.neighbors(current_node):
            if neighbor not in visited:
                signal = G.nodes[current_node]['signal']
                weight = G[current_node][neighbor]['weight']
                threshold = G.nodes[neighbor]['treshold']
                #print(signal, weight, threshold)
                propagated_signal = G.nodes[neighbor]['activation'](signal * weight, threshold)

                # Only propagate if the signal is above the threshold
                if propagated_signal >= threshold:
                    G.nodes[neighbor]['signal'] += propagated_signal
                    queue.append(neighbor)
                    # print(neighbor, propagated_signal)
                G.nodes[current_node]['signal'] -= propagated_signal

def lr(list):
    return [np.round(i, 2) for i in list]

class Agent:
    def __init__(self, G):
        self.G = G.copy()

    def f(self, input):
        input = input[0]
        G = self.G.copy()
        propagate_signal(G, input)
        G_size = len(G.nodes)
        output_start_node = len(G.nodes) - len(input)
        return np.array([G.nodes[i]['signal'] for i in range(output_start_node, G_size)])



x, y = create_xy_samples(one_hot_seq, n=30, noise=0.2)

G = create_random_graph(n=10)
a = Agent(G)
print('x0', lr(x[0]))
print('y_pred', lr(a.f(x[0])), 'y_true', y[0])

print(score_function(x, y, a.f))

@timer
def find_best_graph(x, y, n=5):
    best_score = 100
    best_G = None
    for i in range(n):
        G = create_random_graph(n=7)
        a = Agent(G)
        score = score_function(x, y, a.f)
        if score < best_score:
            best_score = score
            best_a = a
    return best_a, best_score

#_________________________________find best random G_____________________
# best_a, best_score = find_best_graph(x, y, n=100)
# print(best_score, 'sample pred, true', lr(best_a.f(x[0])), lr(y[0]) )
# print(score_function(x, y, best_a.f))

def plotG(G, node_opt='signal', edge_opt='weight'):
    # Get weights and energies for plotting
    edge_weights = nx.get_edge_attributes(G, edge_opt)
    node_energies = nx.get_node_attributes(G, node_opt)

    # Normalize weights and energies for plotting
    max_weight = max(edge_weights.values())
    min_weight = min(edge_weights.values())
    weights = [5 * ((edge_weights[edge] - min_weight) / (max_weight - min_weight)) + 1 for edge in G.edges()]

    max_energy = max(node_energies.values())
    min_energy = min(node_energies.values())
    sizes = [500 * ((node_energies[node] - min_energy) / (max_energy - min_energy + 0.001)) + 100 for node in G.nodes()]

    # Draw the graph
    pos = nx.spring_layout(G)  # Positioning the nodes using the spring layout
    nx.draw(G, pos, with_labels=True, width=weights, node_size=sizes)

    # Show the plot
    plt.show()



#---------------------Generate self growing graph-------------------------
G = create_random_graph(n=10)
# remove all edges
G.remove_edges_from(list(G.edges))

# if nodes simultaniusly have signal, connect them, and create one common node, then connect it to next node
prev_nodes = []
for xtr, ytr in zip(x, y):
    propagate_signal(G, xs)







"""
# _______________Generate from peaces hirarchicly____________________
from itertools import combinations_with_replacement
def generate_graphs_with_self_loops(num_nodes):
    # Generate all possible edges for the given number of nodes, including self-loops
    all_edges = list(combinations_with_replacement(range(num_nodes), 2))
    G = nx.Graph()
    pass


def generate_random_probabilities(n):
    # Generate n random numbers
    random_numbers = np.random.rand(n)
    # Normalize the numbers so they represent probabilities
    normalized_numbers = random_numbers / np.sum(random_numbers)
    return normalized_numbers


def connect_and_renumber_graphs(graphA, graphB, comomn_node=0):
    # Calculate the offset for renumbering nodes in graphB
    offset = len(graphA.nodes)

    # Create a new graph for the renumbered graphB
    renumbered_graphB = nx.relabel_nodes(graphB, lambda x: x + offset if x != comomn_node else comomn_node + offset)
    # Merge graphA and renumbered_graphB
    merged_graph = nx.compose(graphA, renumbered_graphB)
    for neighbor in graphb.neighbors(comomn_node+offset):
        merged_graph.add_edge(comomn_node, neighbor) # Conect A with last B
    merged_graph.remove_node(comomn_node+offset)
    return merged_graph


# Test the function
print(generate_random_probabilities(5))

Peaces_bucket = []
G0 = nx.Graph()
G0.add_node(0, signal=0, activation=activation_function, treshold=0)
Peaces_bucket.append(G0)
G1 = nx.Graph()
G1.add_node(0, signal=0, activation=activation_function, treshold=0)
G1.add_node(1, signal=0, activation=activation_function, treshold=0)
G1.add_edge(0, 1, weight=1)
Peaces_bucket.append(G1)
G2 = nx.Graph()
G2.add_node(0, signal=0, activation=activation_function, treshold=0)
G2.add_node(1, signal=0, activation=activation_function, treshold=0)
G2.add_edges_from([(0, 1), (1, 1), (0, 0)], weight=1)
Peaces_bucket.append(G2)
G3 = nx.Graph()
G3.add_node(0, signal=0, activation=activation_function, treshold=0)
G3.add_node(1, signal=0, activation=activation_function, treshold=0)
G3.add_node(2, signal=0, activation=activation_function, treshold=0)
G3.add_edges_from([(0, 1), (1, 2), (2, 0)], weight=1)
Peaces_bucket.append(G3)

G_base = nx.Graph()
for i in range(8):
    G_base.add_node(i, signal=0, activation=activation_function, treshold=0)

prob = generate_random_probabilities(len(Peaces_bucket))
steps = 4
attemt = 4
last_node = 0
for epoch in range(3):
    G = G_base.copy()
    for i in range(steps):
        peace1 = np.random.choice(Peaces_bucket, p=prob)
        peace2 = np.random.choice(Peaces_bucket, p=prob)
        connected_node = np.random.choice(list(peace1.nodes))
        P = connect_and_renumber_graphs(peace1, peace2, last_node)
"""

