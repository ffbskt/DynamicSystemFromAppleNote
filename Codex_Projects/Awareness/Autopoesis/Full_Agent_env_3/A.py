"""
Ciclic pattern
"""

import pickle
from GraphTransform import transform_G, transform_G_loop
from Graph_visual import visualise_sign_graph, draw_forest, plot_mcts, visualize_graph, plot_graph_act_img
import networkx as nx
from collections import defaultdict
import copy
#import matplotlib.pyplot as plt


def load_graph(graph_path):
    with open(graph_path, 'rb') as f:
        graph = pickle.load(f)
    return graph

# Do not work for 2, 3 nodes or other patterns.
def typing_nodes(G):
    for node, data in G.nodes(data=True):
        if isinstance(data['sign'], int):
            G.nodes[node]['type'] = 'action'
        elif isinstance(data['sign'], str):
            G.nodes[node]['type'] = 'state'
        else:
            G.nodes[node]['type'] = 'reward'

G = load_graph('test_graph')
H_list = list(nx.weakly_connected_components(G))
# Small_G = nx.compose_all([G.subgraph(H) for H in H_list[:20]])
Small_G = nx.DiGraph()
for comp_g in H_list[:8]:
    Small_G = nx.disjoint_union(Small_G, G.subgraph(comp_g))
print(len(G), len(Small_G))
typing_nodes(Small_G)








import networkx as nx
import matplotlib.pyplot as plt

# Initialize the graph
G = nx.DiGraph()

# Define the nodes and their properties
nodes = [
    (1, {'sign': 'a'}), (2, {'sign': 'b'}), (3, {'sign': 'c'}),
    (4, {'sign': 'a'}), (5, {'sign': 'b'}), (6, {'sign': 'c'}),
    (7, {'sign': 'a'}), (8, {'sign': 'b'}), (9, {'sign': 'c'}),
    (11, {'sign': 'x'}), (13, {'sign': 'z'})
]
for node in nodes:
    node[1]['type'] = 'state'

# Add nodes to the graph
G.add_nodes_from(nodes)

# Optionally, add some edges to connect the nodes
edges = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (6, 7), (7, 8), (8, 9), (1,11), (7,13)
]
G.add_edges_from(edges)


# -------------------- concrete ciclic pattern --------------------
def create_concrete_ciclic_pattern(subsign=[], subtype=[]):
    pattern = nx.DiGraph(sign=''.join([str(s) for s in subsign]), type='loop')
    for i, s in enumerate(subsign):
        pattern.add_node(i, subsign=[s], subtype=subtype)
        if i > 0:
            pattern.add_edge(i-1, i)
    # pattern.add_edge(len(subsign)-1, 0)
    return pattern

# def add_sign_circles(G, pattern):
#     for node in G.nodes(data=True):
#         if node[1]['type'] == 'loop':
#             node[1]['sign'] = node[1]['sign'] + '^^' + str(len(node[0]) / len(pattern))

#def check_self_loop()

#visualise_sign_graph(G)
# G = nx.relabel_nodes(G, {1: 0, 2: 0, 3: 0}, copy=False)
# visualise_sign_graph(G)

p = create_concrete_ciclic_pattern(['a', 'b', 'c'], ['state'])
print(p.nodes(data=True))
G = transform_G_loop(G, p)
# add_sign_circles(G, p)
plot_graph_act_img(G, noize=0.3)
print(G.nodes(data=True))
dd
print(Small_G.nodes(data=True))
print(Small_G.edges(data=True))
visualise_sign_graph(Small_G)
p2 = create_concrete_ciclic_pattern(['s', 0], ['state', 'action'])
G = transform_G_loop(Small_G, p2)
add_sign_circles(G, p2)
visualise_sign_graph(G)
#plot_graph_act_img(G, noize=0.3)


"""
pattern_base2 = nx.DiGraph(sign='act_state')
pattern_base2.add_nodes_from(
    [(0, {'sign': None, 'type': 'pattern', 'subsign': [4, 5, 6, 7], 'subtype': ['action']}),
     (1, {'sign': None, 'subsign': None, 'subtype': ['state', ]})])
pattern_base2.add_edge(0, 1)

# count = count_pattern(Small_G, pattern_base2)
# new_patterns = split_by_specify_sign(Small_G, count, pattern_base2)
G = copy.deepcopy(Small_G)
plot_graph_act_img(G, noize=0.5)
# print('new_patterns', new_patterns)#[0].nodes(data=True))
# for name, patterng in new_patterns.items():
G = transform_G(G, pattern_base2)
plot_graph_act_img(G, noize=0.3)

"""