import pickle
from Graph_visual import visualise_sign_graph, draw_forest, plot_mcts, visualize_graph, plot_graph_act_img
import networkx as nx
from collections import defaultdict
import copy
#import matplotlib.pyplot as plt


def load_graph(graph_path):
    with open(graph_path, 'rb') as f:
        graph = pickle.load(f)
    return graph

def save_graph(graph, graph_path):
    with open(graph_path, 'wb') as f:
        pickle.dump(graph, f)

def largest_weakly_connected_subgraph(G):
    wccs = nx.weakly_connected_components(G)
    largest_wcc = max(wccs, key=len)
    largest_wcc_subgraph = G.subgraph(largest_wcc).copy()
    return largest_wcc_subgraph

#for c in H_list[:10]:
#    print(c, [s[1]['sign'] for s in G.nodes(data=True) if s[0] in c])

# ------------------------- MCTS TREE from components -------------------------
def merge_next_node(treeA, treeB, B2A, components):
    if len(components) == 0:
        return treeA
    c_node = components.pop(0)
    #print(treeA.nodes[prev_node]['sign'], treeB.nodes[c_node]['sign'], [treeB.nodes[c_node]['sign'] for c_node in components])
    #if treeA.nodes[prev_node]['sign'] == 'p_1_0':print('merge', treeA.nodes[prev_node]['sign'], treeB.nodes[c_node]['sign'])
    for c_parent_node in treeB.predecessors(c_node):
        prev_node = B2A[c_parent_node]
        for a_node in treeA.successors(prev_node):
            #print('find', treeA.nodes[prev_node]['sign'], treeA.nodes[a_node]['sign'], treeB.nodes[c_node]['sign'])
            if treeA.nodes[a_node]['sign'] == treeB.nodes[c_node]['sign']:
                treeA.nodes[a_node]['n'] += 1
                B2A[c_node] = a_node
                return merge_next_node(treeA, treeB, B2A, components)
        new_node = len(treeA.nodes)
        treeA.add_node(new_node, sign=treeB.nodes[c_node]['sign'], n=1)
        B2A[c_node] = new_node
        treeA.add_edge(prev_node, new_node)
    return merge_next_node(treeA, treeB, B2A, components)


def create_tree_graph(G, component, MctsG=None):
    if MctsG is None:
        MctsG = nx.DiGraph()
        MctsG.add_node(0, sign='s', n=0)
    mcts_index = 0
    for node in component.nodes():
        if next(component.predecessors(node), None) is None and component.nodes[node]['sign'] == 's':
            start_node = node
    dfs_component = list(nx.dfs_preorder_nodes(component, start_node))
    start_comp_node = dfs_component.pop(0)
    B2A = {start_comp_node: 0}
    MctsG.nodes[0]['n'] += 1
    return merge_next_node(MctsG, component, B2A, dfs_component)


def shorted_graph(G, sign_to_compress=-0.95):
    i_compr_node = max(G.nodes) + 1
    G.add_node(i_compr_node, sign=sign_to_compress, n=0, compressed_n={})
    remove_nodes = []
    for node in G.nodes():
        if G.nodes[node]['sign'] == sign_to_compress and i_compr_node != node:
            for parent in G.predecessors(node):
                G.add_edge(parent, i_compr_node)
                G.nodes[i_compr_node]['compressed_n'][parent] = G.nodes[node]['n']
                G.nodes[i_compr_node]['n'] += G.nodes[node]['n']
            for child in G.successors(node):
                G.add_edge(i_compr_node, child)
            remove_nodes.append(node)
    for node in remove_nodes:
        G.remove_node(node)



# _---------------------------------MCTS END-----------------------------------------------------------------

# ------------------------- Quotient Graph -------------------------
# Do not work for 2, 3 nodes or other patterns.
def typing_nodes(G):
    for node, data in G.nodes(data=True):
        G.nodes[node]['id'] = node
        if isinstance(data['sign'], int):
            G.nodes[node]['type'] = 'action'
        elif isinstance(data['sign'], str):
            G.nodes[node]['type'] = 'state'
        else:
            G.nodes[node]['type'] = 'reward'


def partition_by_sign(G):
    node_table = defaultdict(list)
    for node in G.nodes():
        sign = G.nodes[node]['sign']
        node_table[sign].append(node)
    # print('node_table', node_table)
    return node_table


# Define an edge relation
def make_edge_relation(G):
    def edge_relation(B, C):
        #print(B, C, any((u, v) in G.edges() for u in B for v in C))
        return any((u, v) in G.edges() for u in B for v in C)
    return edge_relation



def add_data_to_quotient(Q, G):
    for n, data in (Q.nodes(data=True)):
        node, subdata = list(data['graph'].nodes(data=True))[0]
        Q.nodes[n]['sign'] = subdata['sign']
        Q.nodes[n]['n'] = len(n)


# ------------------------- Quotient Graph END -------------------------
# ------------------------- Row group transformation -------------------------


def find_isomorphisms(G, pattern_base, node_match=None, edge_match=None):
    return nx.algorithms.isomorphism.GraphMatcher(
        G, pattern_base, node_match=node_match, edge_match=edge_match).subgraph_isomorphisms_iter()


def node_match(node, pattern_node):
    if pattern_node['subsign'] is not None:
        return (node['sign'] in pattern_node['subsign']
            and node['type'] in pattern_node['subtype'])
    # print('sss', node['sign'], pattern_node, node['type'] in pattern_node['type'])
    return node['type'] in pattern_node['subtype']


def count_pattern(G, pattern, edge_match=None):
    matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern, node_match=node_match)
    return list(matcher.subgraph_isomorphisms_iter())


def partition_G(G, pattern_list, pattern_sign, pattern_type='pattern'):
    node_table = defaultdict(list)
    in_nodes = set()
    for pattern in pattern_list:
        if pattern.keys() & in_nodes:
            continue
        in_nodes = in_nodes.union(set(pattern.keys()))
        #print(in_nodes, pattern.keys())
        node_table[pattern_sign].extend(pattern.keys())
    # add rest nodes:
    for node in G.nodes():
        if node not in in_nodes:
            node_table[node].append(node)
    name_table = {}
    for k, v in node_table.items():
        if k == pattern_sign:
            name_table[frozenset(v)] = [k, pattern_type]
        else:
            name_table[frozenset(v)] = [G.nodes[v[0]]['sign'], G.nodes[v[0]]['type']]
    return node_table, name_table

def add_data_to_quotient(Q, name_table):
    for n, data in (Q.nodes(data=True)):
        #print(n, data)
        #node, data = list(data['graph'].nodes(data=True))[0]
        #print(sub_g)
        Q.nodes[n]['sign'] = name_table[n][0]
        Q.nodes[n]['type'] = name_table[n][1]
        Q.nodes[n]['n'] = len(n)

# def get_compose_sign(G, nodes):
#     new_sign = ''
#     for n in nodes:
#         new_sign += str(G.nodes[n]['sign']) + '^'
#     return new_sign[:-1]
#
# def generalize_by_sign(G, count):
#     pattern_names = defaultdict(list)
#     for pattern_iso in count:
#         general_name = get_compose_sign(G, pattern_iso.keys())
#         pattern_names[general_name].append(pattern_iso)
#         # TODO: return also a key to do not repeat isomorphism search
#     return pattern_names

# def split_by_specify_sign(G, count, pattern):
#     pattern_names = generalize_by_sign(G, count)
#     new_patterns = defaultdict(list)
#     for pattern_name, patterns_iso in pattern_names.items():
#         new_pattern = copy.deepcopy(pattern)
#         new_pattern.graph['sign'] = pattern_name
#         #print(pattern_name, patterns_iso)
#         # for pattern_iso in patterns_iso:
#         for k, v in patterns_iso[0].items():
#             #print(patterns_iso, new_pattern.nodes[v]['subsign'], [G.nodes[k]['sign']])
#             new_pattern.nodes[v]['subsign'] = [G.nodes[k]['sign']]
#         new_patterns[pattern_name] = new_pattern
#     #print(new_patterns['1^p_1_0'].nodes(data=True), new_patterns, )
#     return new_patterns

def transform_G(G, pattern):
    # print(pattern, pattern.nodes(data=True))
    count = count_pattern(G, pattern)
    pattern_sign = pattern.graph['sign']
    pattern_type = 'pattern'
    if 'type' in pattern.graph:
        pattern_type = pattern.graph['type']
    node_table, name_table = partition_G(G, count, pattern_sign, pattern_type=pattern_type)
    edge_relation = make_edge_relation(G)
    newG = nx.quotient_graph(G, node_table, edge_relation=edge_relation)  # , node_data=node_data)
    add_data_to_quotient(newG, name_table)
    return newG

def find_components(node_table, pattern):
    components = []
    for k, v in node_table.items():
        if len(k) >= len(pattern):
            components.append(v)
    return components

# -------------- Loop with relabeling--------------------------

def transform_G_loop(G, pattern):
    # print(pattern, pattern.nodes(data=True))
    count = count_pattern(G, pattern)
    print('ss', count)
    # full_dict = {}
    # name_dict = {}
    # for i, dict_g2p in enumerate(count):
    #     for g_nodes in dict_g2p:
    #         new_node = str(pattern.graph['sign']) + str(i)
    #         dict_g2p[g_nodes] = str(pattern.graph['sign']) + str(i)
    #         name_dict[new_node] = new_node
    #     full_dict.update(dict_g2p)
    # print('pnodes', count)
    # newG = nx.relabel_nodes(G, full_dict, copy=True)
    node_table = []
    for iso in count:
        node_table.append(set(iso.keys()))
    newG = nx.quotient_graph(G, node_table)
    for node in newG.nodes(data=True):
        if node[0] in [frozenset(pat.keys()) for pat in count]:
            node[1]['sign'] = pattern.graph['sign']
            if [node[0], node[0]] in newG.edges():
                newG.remove_edge(node[0], node[0])
    print('newG', newG.nodes(data=True))
    print('newG', newG.edges(data=True))


    # for node in newG.nodes(data=True):
    #     if node[0] in name_dict:
    #         node[1]['sign'] = name_dict[node[0]]
    #         if [node[0], node[0]] in newG.edges():
    #             newG.remove_edge(node[0], node[0])
    return newG

    # pattern_sign = pattern.graph['sign']
    # pattern_type = 'pattern'
    # if 'type' in pattern.graph:
    #     pattern_type = pattern.graph['type']
    # node_table, name_table = partition_G(G, count, pattern_sign, pattern_type=pattern_type)
    # #print('sd',  node_table, name_table)
    # # for each node find wich going one by one. And run quotin on it separatly.
    # #jk
    # edge_relation = make_edge_relation(G)
    # newG = nx.quotient_graph(G, node_table, edge_relation=edge_relation)  # , node_data=node_data)
    # add_data_to_quotient(newG, name_table)
    # return newG








#pattern_base.add_node('s', type=['state', 'action'])
# pattern_base2 = nx.DiGraph()
# pattern_base2.add_nodes_from([(1, {'type': ['state', 'action', 'reward']}), (0, {'type': ['state', 'action']})])
# pattern_base2.add_edge(1,0)
#
# CG = CompressGraph(Small_G, match_func=None)
# newG, absent_edges = CG.create_new_pattern_graph(Small_G, pattern_base=pattern_base)
# print(newG.nodes(data=True))
# plot_graph_act_img(newG, noize=0.3)

# c1 48, 51, 43. -095 45
# ------------------------- Any letters space transformation -------------------------

# ------------------------- Circle transformation  -------------------------

def create_manuG():
    G = nx.DiGraph()

    # Define the nodes and their properties
    nodes = [
        (1, {'sign': 'a'}), (2, {'sign': 'a'}), (3, {'sign': 'a'}),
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
        (6, 7), (7, 8), (8, 9), (1, 11), (7, 13)
    ]
    G.add_edges_from(edges)
    return G

if __name__ == '__main__':
    G = load_graph('test_graph')
    H_list = list(nx.weakly_connected_components(G))
    # Small_G = nx.compose_all([G.subgraph(H) for H in H_list[:20]])
    Small_G = nx.DiGraph()
    for comp_g in H_list[:2]:
        Small_G = nx.disjoint_union(Small_G, G.subgraph(comp_g))
    print(len(G), len(Small_G))
    typing_nodes(Small_G)
    print(G.nodes(data=True))
    print(G.edges(data=True))
    print(Small_G.nodes(data=True))
    # --------MCTS TREE from components----------------
    McstG = create_tree_graph(G, G.subgraph(H_list[0]))
    for c in H_list[:100]:
        McstG = create_tree_graph(G, G.subgraph(c), MctsG=McstG)
    #G = McstG

    # shorted_graph(G, -0.95)
    # shorted_graph(G, 1.01)
    # shorted_graph(G, -0.01)
    # shorted_graph(G, -1.0)
    # shorted_graph(G, 'out_of_bounds')
    # plot_mcts(G)

    # --------------MultiMCTS tree.-------------------------
    def count_reward(G, node=1.01):
        sum_rew = 0
        for cnode in G.nodes():
            if G.nodes[cnode]['sign'] == node:
                sum_rew += node * G.nodes[cnode]['n']
        return sum_rew

    def count_prob(G, node=1.01):
        sum_prob = []
        for n in G.nodes():
            if G.nodes[n]['sign'] == node:
                # print(G.nodes[n]['sign'], n)
                predc = next(G.predecessors(n))
                sum_prob.append((G.nodes[n]['n'], G.nodes[predc]['n'], G.nodes[predc]['sign']))
        return sum_prob
    print(count_reward(McstG, 1.01), count_prob(McstG, 1.01))
    #print(McstG.nodes(data=True))
    #plot_mcts(McstG)

    for c in H_list[100:200]:
        McstG = create_tree_graph(G, G.subgraph(c), MctsG=McstG)
    #G = McstG
    print(count_reward(McstG, 1.01))
    for c in H_list[300:400]:
        McstG = create_tree_graph(G, G.subgraph(c), MctsG=McstG)
    #G = McstG
    print(count_reward(McstG, 1.01))
    # plot_mcts(McstG)
    print(count_prob(McstG, 1.01))




    # ------------- Partition by one node pattern---------------
    pattern_any_state = nx.DiGraph()
    pattern_any_state.add_node('any_state', sign='any_state', type='pattern',
                               subsign=None, subtype=['state'])
    count = count_pattern(Small_G, pattern_any_state)
    print('c', count)
    node_table, name_table = partition_G(Small_G, count, 'any_state')
    print(node_table)
    Q = nx.quotient_graph(Small_G, node_table)  # , node_data=node_data)
    add_data_to_quotient(Q, name_table)
    print(Q.nodes(data=True))
    print(Q.edges(data=True))

    # ------------- one more pattern----------------
    pattern_any_reward = nx.DiGraph()
    pattern_any_reward.add_node('any_reward', sign='any_reward', type='pattern',
                                subsign=None, subtype=['reward'])
    count = count_pattern(Q, pattern_any_reward)
    node_table, name_table = partition_G(Q, count, 'any_reward')
    edge_relation = make_edge_relation(Q)
    Q = nx.quotient_graph(Q, node_table, edge_relation=edge_relation)  # , node_data=node_data)
    add_data_to_quotient(Q, name_table)

    # plot_graph_act_img(Q, noize=0.5)

    # ---------- Two node pattern ----------------

    pattern_base2 = nx.DiGraph(sign='act_state')
    pattern_base2.add_nodes_from(
        [(0, {'sign': None, 'type': 'pattern', 'subsign': [4, 5, 6, 7], 'subtype': ['action']}),
         (1, {'sign': None, 'subsign': None, 'subtype': ['state', ]})])
    pattern_base2.add_edge(0, 1)

    # count = count_pattern(Small_G, pattern_base2)
    # new_patterns = split_by_specify_sign(Small_G, count, pattern_base2)
    G = copy.deepcopy(Small_G)
    #plot_graph_act_img(G, noize=0.5)
    # print('new_patterns', new_patterns)#[0].nodes(data=True))
    # for name, patterng in new_patterns.items():
    print(G.nodes(data=True))
    G = transform_G(G, pattern_base2)
    print(G.nodes(data=True))
    #plot_graph_act_img(G, noize=0.3)







