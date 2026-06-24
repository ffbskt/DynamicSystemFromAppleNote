
import torch.optim as optim
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils import clip_grad_norm_
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(4)
torch.random.manual_seed(8)


def convert_to_numpy(G):
    for node in G.nodes:
        for attr in G.nodes[node]:
            if isinstance(G.nodes[node][attr], torch.Tensor):
                G.nodes[node][attr] = G.nodes[node][attr].detach().numpy()
                G.nodes[node][attr] = G.nodes[node][attr].reshape(-1)[0]
    for edge in G.edges:
        for attr in G[edge[0]][edge[1]]:
            if isinstance(G[edge[0]][edge[1]][attr], torch.Tensor):
                G[edge[0]][edge[1]][attr] = G[edge[0]][edge[1]][attr].detach().numpy()
                G[edge[0]][edge[1]][attr].reshape(-1)
                G[edge[0]][edge[1]][attr] = G[edge[0]][edge[1]][attr].reshape(-1)[0]
    return G

def remove_zero_edges(G):
    for edge in G.edges:
        if (G[edge[0]][edge[1]]['weight']) ** 2 < 0.1:
            G.remove_edge(edge[0], edge[1])
    return G

def activation_function(x, threshold=0.5):
    return torch.relu(x - threshold)

def create_random_graph(n=3):
    G = nx.Graph()
    nodes = list(range(n))
    for node in nodes:
        treshold = np.random.choice([0.3])
        G.add_node(node, signal=torch.tensor([0.0], requires_grad=True, dtype=torch.float32), activation=activation_function,
                   threshold=torch.tensor([treshold], requires_grad=True, dtype=torch.float32))

    # Add edges between all pairs of nodes with random weights
    d = set()
    for node1 in nodes:
        for node2 in nodes:
            if (node1, node2) in d or (node2, node1) in d:
                continue
            d.add((node1, node2))
            #w = torch.tensor([torch.randint(0, 2, (1,))], requires_grad=True, dtype=torch.float32)
            w = np.random.choice([0, 0.5, 1])
            w = torch.tensor([w], requires_grad=True, dtype=torch.float32)
            G.add_edge(node1, node2, weight=w)

    return G

def reset_signals(G, input_batch_size=1):
    for node in G.nodes:
        G.nodes[node]['signal'] = torch.zeros(input_batch_size, requires_grad=True)

def noiseG(G, input_batch_size=1):
    for node in G.nodes:
        v = torch.tensor([G.nodes[node]['threshold'] + torch.randn(1) * 0.1], requires_grad=True, dtype=torch.float32)
        G.nodes[node]['threshold'] = v
    for edges in G.edges:
        v = torch.tensor([G.edges[edges]['weight'] + torch.randn(1) * 0.1], requires_grad=True, dtype=torch.float32)
        G.edges[edges]['weight'] = v

def propagate_signal(G, input):
    queue = []
    #print(input)
    for i in range(input.shape[2]):
        G.nodes[i]['signal'] = input[:, 0, i]
        #print(i, G.nodes[i]['signal'])
        queue.append(i)
    visited = set()

    while queue:
        current_node = queue.pop(0)
        visited.add(current_node)

        for neighbor in G.neighbors(current_node):
            if neighbor not in visited:
                signal = G.nodes[current_node]['signal']
                weight = G[current_node][neighbor]['weight']
                threshold = G.nodes[neighbor]['threshold']
                propagated_signal = G.nodes[neighbor]['activation'](signal * weight, threshold)

                # Only propagate if the signal is above the threshold
                treshold_m = torch.where(propagated_signal >= threshold, torch.tensor([1.0]), torch.tensor([0.0]))
                propagated_signal = propagated_signal * treshold_m
                G.nodes[neighbor]['signal'] = G.nodes[neighbor]['signal'] + propagated_signal.squeeze(0)

                if torch.any(treshold_m):
                    queue.append(neighbor)
                G.nodes[current_node]['signal'] = G.nodes[current_node]['signal'] - propagated_signal
                #print(neighbor, G.nodes[neighbor]['signal'], G.nodes[current_node]['signal'])
    return G

def score_function(dataloader, G, loss_fn=torch.nn.MSELoss()):
    score = []
    for batch in dataloader:
        propagate_signal(G, batch[0])

        y_pred = torch.stack([G.nodes[i]['signal'] for i in [4, 5, 6]], dim=1)
        score.append(loss_fn(y_pred, batch[1]).item())
        reset_signals(G, input_batch_size=batch_size)
    return np.mean(score)

def find_best_graph(dataloader, n_graphs=5, graph_size=8):
    best_score = 100
    best_G = None
    for i in range(n_graphs):
        G = create_random_graph(n=graph_size)
        score = score_function(dataloader, G)
        if score < best_score:
            best_score = score
            best_a = G
    return best_a, best_score

def demonstrate(G, n=4):
    batch = next(iter(dataloader))
    propagate_signal(G, batch[0])
    y_pred = torch.stack([G.nodes[i]['signal'] for i in [4, 5, 6]], dim=1)
    data = [(pr, test) for pr, test in zip(y_pred, batch[1])]
    data = sorted(data, key=lambda x: torch.abs(x[0] - x[1]).sum().item())

    for pr, ty in data[:n]:
        print('y_pred', [np.round(v, 2) for v in pr.tolist()], '\ny_true', ty.tolist(), '\n')

    print("Thresholds and weights")
    for node in G.nodes:
        print(node, np.round(G.nodes[node]['threshold'].item(), 2), end=' | ')
    print()
    for i, j in G.edges:
        print(i, j, np.round(G[i][j]['weight'].item(), 2), end=' | ')
    print()

def plotG(G, node_opt='signal', edge_opt='weight'):
    # Get weights and energies for plotting
    edge_weights = nx.get_edge_attributes(G, edge_opt)
    node_energies = nx.get_node_attributes(G, node_opt)

    # Normalize weights and energies for plotting
    max_weight = max(edge_weights.values())
    min_weight = min(edge_weights.values())
    weights = [5 * ((edge_weights[edge] - min_weight) / (max_weight - min_weight+0.01)) + 1 for edge in G.edges()]

    max_energy = max(node_energies.values())
    min_energy = min(node_energies.values())
    sizes = [500 * ((node_energies[node] - min_energy) / (max_energy - min_energy + 0.001)) + 100 for node in G.nodes()]

    # Draw the graph
    #pos = nx.spring_layout(G)  # Positioning the nodes using the spring layout
    pos = nx.circular_layout(G)
    nx.draw(G, pos, with_labels=True, width=weights, node_size=sizes)

    # Show the plot
    plt.show()




def seq_to_one_hot(seq):
    one_hot = np.zeros((len(seq), len(set(seq))))
    for i, s in enumerate(seq):
        one_hot[i, ord(s) - ord('a')] = 1
    return one_hot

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



# ______________Find best graph___________________________

seq = 'abc'

x, y = create_xy_samples(seq_to_one_hot(seq), n=100, noise=0.01)

# Convert numpy arrays to Dataloader
x_tensor = torch.from_numpy(x).float()
y_tensor = torch.from_numpy(y).float()
dataset = TensorDataset(x_tensor, y_tensor)
batch_size = 10
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


# G = create_random_graph(10)
# reset_signals(G, input_batch_size=batch_size)
# #convert_to_numpy(G)
# #plotG(G, node_opt='threshold', edge_opt='weight')
# batch = next(iter(dataloader)) # [X, y]
# propagate_signal(G, batch[0])
#print(batch[0], G.nodes[3]['signal'])


# _____________find best graph___________________________

loss_fn = torch.nn.MSELoss()
import time
start = time.time()
G, best_score = find_best_graph(dataloader, n_graphs=100, graph_size=7)
print('time', time.time() - start)




print('best score', best_score)
remove_zero_edges(G)
print(score_function(dataloader, G))
demonstrate(G)
rG = G.copy()

# ____________train process______________________________________________________


#G = create_random_graph(10)
noiseG(G)

loss_fn = torch.nn.MSELoss()
# Penalty function if needed
def f(x):
    return (4000 * (x - 0.5)**2 * (x - 1.0)**2 * (x) **2) **(1/4)

params = []
for i, j in G.edges:
    params.append(G[i][j]['weight'])
for i in G.nodes:
    params.append(G.nodes[i]['threshold'])

optimizer = optim.SGD([{'params': params}, ], lr=0.1)

lr_data = []
for epoch in range(4):  # number of epochs
    for batch in dataloader:
        propagate_signal(G, batch[0])
        y_pred = torch.stack([G.nodes[i]['signal'] for i in [4, 5, 6]], dim=1)
        #print(y_pred.shape, batch[1].shape)
        penalty = sum(f(param) for param in params)
        loss = loss_fn(y_pred, batch[1]) # + penalty
        #print(loss.item())
        lr_data.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
        reset_signals(G, input_batch_size=batch_size)

    if epoch % 1 == 0:
        print(epoch, loss.item())

plt.plot(lr_data)
plt.show()
demonstrate(G)


convert_to_numpy(G)
plotG(G, node_opt='threshold', edge_opt='weight')









if __name__ == '__main__':
    pass

    # Train examples--------------------------------

    if False:
        # Define a simple function f(w, b, x) = w*x + b
        def f(w, b, x):
            return w * x + b


        # Initialize variables w, b, and x
        w = torch.tensor([1.0], requires_grad=True)
        b = torch.tensor([2.0], requires_grad=True)
        x = torch.tensor([3.0])

        # Forward pass: compute the value of the function
        y = f(w, b, x)

        # Compute gradients of w and b with respect to y
        y.backward()

        # Print the gradients
        print(y)
        print(f'Gradient of w: {w.grad.item()}')
        print(f'Gradient of b: {b.grad.item()}')

        # Define an optimizer (Stochastic Gradient Descent)
        optimizer = torch.optim.SGD([w, b], lr=0.1)

        # One step of optimization (gradient descent)
        optimizer.step()

        # Print the updated values of w and b
        print(f'Updated w: {w.item()}')
        print(f'Updated b: {b.item()}')
        print(f(w, b, x))


# -----------------Ideal Graph--------------------------------

G = nx.Graph()
for i in range(9):
    G.add_node(i, signal=torch.tensor([0.0], requires_grad=True, dtype=torch.float32),
               activation=activation_function,
               threshold=torch.tensor([0.0], requires_grad=True, dtype=torch.float32))
G.add_edges_from([(0, 6),(1, 7),(2, 8),(3, 3)])
for i, j in G.edges:
    G[i][j]['weight'] = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)

reset_signals(G, input_batch_size=batch_size)
print("Ideal Artifitial graph", score_function(dataloader, G))
G, best_score = G, score_function(dataloader, G)
convert_to_numpy(G)
plotG(G, node_opt='threshold', edge_opt='weight')
# demonstrate(G, n=20)


# # best random Graph
convert_to_numpy(rG)
plotG(rG, node_opt='threshold', edge_opt='weight')
