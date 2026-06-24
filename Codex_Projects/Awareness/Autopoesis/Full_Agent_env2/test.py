import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import SpectralEmbedding

# Create a graph
G = nx.karate_club_graph()
import networkx as nx
import matplotlib.pyplot as plt

# Create the Karate Club graph
G = nx.karate_club_graph()

# Compute the spectral layout
pos = nx.spectral_layout(G)

# Draw the graph
plt.figure(figsize=(8, 8))
nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=500, font_size=10, font_weight='bold')
plt.title("Spectral Embedding of Karate Club Graph")
plt.show()
xx
# Compute the Laplacian matrix
L = nx.laplacian_matrix(G).astype(float)
L_clean = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
for i in (L.toarray()):
    print(i)

# Perform spectral embedding
embedding = SpectralEmbedding(n_components=2, affinity='precomputed')
pos = embedding.fit_transform(L_clean.toarray())

# Plot the graph with the spectral embedding
plt.figure(figsize=(8, 8))
nx.draw(G, pos=pos, with_labels=True, node_color='lightblue', edge_color='gray')
plt.title("Spectral Embedding of Karate Club Graph")
plt.show()

xx

# Create a directed graph
G = nx.DiGraph()
G.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 2), (5, 6), (6, 7), (7, 5), (8, 9)])

# Define a partition of the nodes into even and odd
def partition(G):
    other = [frozenset([node,]) for node in G if node % 2 != 0]
    #print(list(map(frozenset, other)))
    return {frozenset([node for node in G if node % 2 == 0]), *other}


def partition(G):
    # Nodes with no predecessors (in-degree 0)
    no_predecessors = [node for node in G.nodes() if G.in_degree(node) == 0]

    # All other nodes
    other_nodes = [frozenset([node,]) for node in G.nodes() if G.in_degree(node) > 0]

    return {frozenset(no_predecessors), *other_nodes}

# Define an edge relation
def edge_relation(B, C):
    #print(list((u, v) in G.edges() for u in B for v in C))
    #print(any((u, v) in G.edges() for u in B for v in C))
    #print(B, C)
    return any((u, v) in G.edges() for u in B for v in C)



# Create the quotient graph
Q = nx.quotient_graph(G, partition(G), edge_relation=edge_relation)
for n in Q.nodes(data=True):
    print(n)
xx
# Draw the original and quotient graph
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 6))
plt.subplot(121)
nx.draw(G, with_labels=True, node_color='lightblue')
plt.title('Original Graph')
plt.subplot(122)
nx.draw(Q, with_labels=True, node_color='lightgreen')
plt.title('Quotient Graph')
plt.show()
