import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
np.random.seed(0)
# Constants
k_r = 1
k_a = 1
learning_rate = 0.01
tolerance = 1e-3


"""
Find best node vectors for a given graph. For image and maybe for some optimization problems.
Need to do:
1) Add weights as log(P(w,c)/ P(w)P(c)) to the potential energy Positive Pointwise Mutual Information (PPMI)
2) Add fields to structure the graph no simetricaly
3) Add subgraphs and node weights compute by reward or another function
"""


def distance(node1, node2):
    return np.linalg.norm(node1 - node2) + float(1e-9)

# def potential_energy_magnetic(balls, k_r=5):
#     for i in range(len(balls)):
#         for j in range(i + 1, len(balls)):
#             d = distance(balls[i], balls[j])
#             V += k_r / d
#     return k_r / d

# def potential_energy(balls):
#     V = 0
#     pairs = [(0, 1), (1, 2), (2, 0)]
#     for (i, j) in pairs:
#         d = distance(balls[i], balls[j])
#         V += 0.5 * k * (d - l_0)**2
#     return V

def hamiltonian(nodes):
    H = 0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = distance(nodes[i], nodes[j])
            H += k_r / d
            H += k_a * (1.0 - distance(nodes[i], nodes[j]))**2
    return H

def gradient(nodes):
    grad = np.zeros_like(nodes)
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                r_ij = nodes[i] - nodes[j]
                d = distance(nodes[i], nodes[j])
                repulsive_grad = -k_r * r_ij / d ** 3
                attractive_grad = -2 * k_a * (1.0 - d) * r_ij / d
                grad[i] = grad[i] + repulsive_grad + attractive_grad

    return grad



def optimize_position(nodes, learning_rate=0.01, tolerance=1e-1):
    #nodes = 0.01 * np.random.rand(nodes.shape)
    #nodes[2] = [0, 0]
    prev_H = hamiltonian(nodes)
    while True:
        grad = gradient(nodes)
        nodes = nodes - learning_rate * grad
        current_H = hamiltonian(nodes)
        if abs(prev_H - current_H) < tolerance:
            break
        prev_H = current_H
    return nodes, current_H

if __name__ == '__main__':
    rendom_graph = nx.erdos_renyi_graph(15, 0.5)
    pos = nx.spring_layout(rendom_graph)
    print(pos)

    # Initial coordinates
    nodes = np.array([[0, 0], [1, 1], [1, 2]])
    nodes = np.array(list(pos.values()))



    nx.draw(rendom_graph, pos, with_labels=True)
    plt.show()

    # Gradient descent
    nodes = np.random.rand(15, 2)
    prev_H = hamiltonian(nodes)
    print("Initial Hamiltonian:", prev_H, nodes)



    h_list = []
    while True:
        grad = gradient(nodes)
        nodes = nodes - learning_rate * grad
        current_H = hamiltonian(nodes)
        if abs(prev_H - current_H) < tolerance:
            break
        if len(h_list) % 100 == 0:
            print("Iteration:", len(h_list), "Hamiltonian:", current_H)
        if len(h_list) > 100000:
            break
        prev_H = current_H
        h_list.append(current_H)

    print("Optimized coordinates:", nodes)
    print("Minimum Hamiltonian:", current_H)
    #plt.plot(h_list)
    #plt.show()
    print(nodes[0].shape)
    random_pos = {i: np.random.rand(2) for i in range(len(nodes))}
    pos2 = {i: nodes[i] for i in range(len(nodes))}

    plt.figure(figsize=(8, 8))
    plt.subplot(131)
    nx.draw(rendom_graph, pos=pos, with_labels=True, node_color='lightblue')
    plt.title('Original Graph')
    plt.subplot(132)
    nx.draw(rendom_graph, pos=random_pos, with_labels=True, node_color='lightgreen')
    plt.title('Random Graph')
    plt.subplot(133)
    nx.draw(rendom_graph, pos=pos2, with_labels=True, node_color='lightgreen')
    plt.title('Optimized Graph')
    plt.show()