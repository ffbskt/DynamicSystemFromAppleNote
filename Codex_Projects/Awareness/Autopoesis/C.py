import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# Define the activation function
def activation_function(x):
    return 1 / (1 + np.exp(-x))  # Sigmoid function

# Create a directed graph
G = nx.Graph()

# Add nodes with activation function
for i in range(5):
    G.add_node(i, activation=activation_function)

# Add edges with weights
for i in range(4):
    G.add_edge(i, i+1, weight=np.random.rand())



# Simulate signal propagation
def propagate_signal(G, initial_node, initial_signal):
    # Set the initial signal
    G.nodes[initial_node]['signal'] = initial_signal

    # Propagate the signal
    for i in range(initial_node, len(G.nodes)-1):
        signal = G.nodes[i]['signal']
        weight = G[i][i+1]['weight']
        G.nodes[i+1]['signal'] = G.nodes[i+1]['activation'](signal * weight)

# Propagate signal from node 0
# propagate_signal(G, 0, 1)
#
# # Print the final signal at each node
# for i in range(5):
#     print(f"Node {i}: {G.nodes[i]['signal']}")

#______________________All with all_________________________________
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import string

np.random.seed(4)

# Create a new graph
G = nx.Graph()

def activation_function(x):
    new_arr = np.zeros_like(x)
    for i, v in enumerate(x):
        if v > 0.3:
            new_arr[i] = v
    return new_arr

def activation_function(x):
    if x > 0.3:
        return x
    return 0


# x = np.arange(-2, 2, 0.05)
# y = activation_function(x)
# plt.plot(x, y)
# plt.show()
# cc
# Add nodes 1-5 and a-n with random 'energy' values
nodes = list(range(1, 6)) #+ list(string.ascii_lowercase[:8])
for node in nodes:
    G.add_node(node, signal=np.random.rand(), activation=activation_function)

# Add edges between all pairs of nodes with random weights
d = set()
for node1 in nodes:
    for node2 in nodes:
        if node1 == node2 or (node1, node2) in d or (node2, node1) in d:
            continue
          # Ensure each pair is considered only once
        d.add((node1, node2))
        G.add_edge(node1, node2, weight=np.random.rand())

seq = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]

copyG = G.copy()

# Simulate signal propagation
# Function to propagate the signal through the graph
def propagate_signal(G, initial_node, initial_signal, threshold=0.01):
    # Set the initial signal
    G.nodes[initial_node]['signal'] = initial_signal

    # Create a queue of nodes to visit
    queue = [initial_node]
    visited = set()

    # Propagate the signal through the graph
    while queue:
        current_node = queue.pop(0)
        visited.add(current_node)

        for neighbor in G.neighbors(current_node):
            if neighbor not in visited:
                signal = G.nodes[current_node]['signal']
                weight = G[current_node][neighbor]['weight']
                propagated_signal = G.nodes[neighbor]['activation'](signal * weight)

                # Only propagate if the signal is above the threshold
                if propagated_signal >= threshold:
                    G.nodes[neighbor]['signal'] += propagated_signal
                    queue.append(neighbor)
                    # print(neighbor, propagated_signal)
                G.nodes[current_node]['signal'] -= propagated_signal



# Propagate signal from node 1 with initial signal strength of 1
def get_signal(G, node_from, node_to):
    copyG = G.copy()
    n1 = np.arange(0, 1, 0.01)
    n5y = []
    for i in n1:
        propagate_signal(G, node_from, i)
        n5y.append(G.nodes[node_to]['signal'])
        G = copyG.copy()
    return n1, n5y

# n1, n5y = get_signal(G, 1, 5)
# n5_n1, n5_n1y = get_signal(G, 5, 1)
# n3_n1, n3_n1y = get_signal(G, 3, 1)
# n1_n3, n1_n3y = get_signal(G, 1, 3)
#
# plt.plot(n1, n5y, label='n1')
# plt.plot(n5_n1, n5_n1y, label='n5')
# plt.plot(n3_n1, n3_n1y, label='n3')
# plt.plot(n1_n3, n1_n3y, label='n1')
# plt.legend()
# #plt.show()
#
# for n in range(1, 6):
#     f, to = get_signal(G, n, 3)
#     plt.plot(f, to, label=f'n{n}')
# plt.legend()
# #plt.show()

def plotG(G):
    # Get weights and energies for plotting
    edge_weights = nx.get_edge_attributes(G, 'weight')
    node_energies = nx.get_node_attributes(G, 'signal')

    # Normalize weights and energies for plotting
    max_weight = max(edge_weights.values())
    min_weight = min(edge_weights.values())
    weights = [5 * ((edge_weights[edge] - min_weight) / (max_weight - min_weight)) + 1 for edge in G.edges()]

    max_energy = max(node_energies.values())
    min_energy = min(node_energies.values())
    sizes = [500 * ((node_energies[node] - min_energy) / (max_energy - min_energy)) + 100 for node in G.nodes()]

    # Draw the graph
    pos = nx.spring_layout(G)  # Positioning the nodes using the spring layout
    nx.draw(G, pos, with_labels=True, width=weights, node_size=sizes)

    # Show the plot
    plt.show()
# G = copyG.copy()
# #plotG(G)
# for s in [2,1,5]:
#
#     propagate_signal(G, initial_node=s, initial_signal=1)
#     print( 'n3', G.nodes[4]['signal'])
#
# print('init')
# G = copyG.copy()
# for s in [1,2,5]:
#     #for step in range(3):
#     propagate_signal(G, initial_node=s, initial_signal=1)
#     print( 'n3', G.nodes[4]['signal'])

from itertools import permutations, product
import time

# Generate all possible sequences of 1, 2, 3
sequences = list(product([1, 2, 3], repeat=3))
sequences += list(permutations([1, 2], 2))
sequences += list(permutations([1, 3, 4], 2))

# Create the train set (x_train) and the corresponding labels (y_train)
x_train = []
y_train = []
for seq in sequences:
    x_train.append(seq)
    if seq == (1, 2, 3):
        y_train.append(1)
    else:
        y_train.append(0)

# find best G that predict y_train

def G_new_param(G):
    for i in G.nodes:
        G.nodes[i]['signal'] = 0
    for i in G.edges:
        G.edges[i]['weight'] = np.random.rand()
    return G

def test_G(G, x_train, y_train, out_node=4):
    score = []
    bad_seq = []
    Gp = G.copy()
    Gcopy = G.copy()
    #print(']]]]]]]',Gp == Gcopy)
    for seq, y in zip(x_train, y_train):
        G = Gcopy.copy()
        for s in seq:
            propagate_signal(G, initial_node=s, initial_signal=1)


        if np.abs(y - G.nodes[out_node]['signal']) > 0.1:
            score.append(0)
            bad_seq.append(seq)
        else:
            score.append(1)
        if y == 1 and np.abs(y - G.nodes[out_node]['signal']) < 0.1:
            score.append(len(x_train))


        #print(Gp == Gcopy)
    return np.mean(score), score, bad_seq

P = G.copy()
strt = time.time()
test_G(G, x_train, y_train)
print('T', time.time() - strt)
#print(P.nodes(data=True))
#print(G.nodes(data=True))
#print(nx.utils.graphs_equal(P, G))
#ii
strt = time.time()
print(x_train)
scores = []
max_sc_G = [-1, None]
for epoch in range(100):
    G = G_new_param(G)
    score, _, _ = test_G(G, x_train, y_train)
    scores.append(score)
    if score > max_sc_G[0]:
        print(score)
        max_sc_G = [score, G.copy()]

print('T', time.time() - strt)

print(sorted(scores, reverse=True)[:10])

def input_seq(G, seq, out_node=4):
    for s in seq:
        propagate_signal(G, initial_node=s, initial_signal=1)
    return G.nodes[out_node]['signal']


G__ = max_sc_G[1].copy()
sc, fsc, bsc = test_G(max_sc_G[1], x_train, y_train)
print(sc, bsc, fsc)
print(nx.utils.graphs_equal(G__ , max_sc_G[1]))

sc, fsc, bsc = test_G(max_sc_G[1], x_train, y_train)
print(sc, bsc, fsc)

print(nx.utils.graphs_equal(G__ , max_sc_G[1]))

#plotG(G)