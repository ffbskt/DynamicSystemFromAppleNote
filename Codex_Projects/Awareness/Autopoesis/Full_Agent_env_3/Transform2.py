import pickle
from Graph_visual import visualise_sign_graph, draw_forest, plot_mcts, visualize_graph, plot_graph_act_img
from GraphTransform import transform_G, transform_G_loop, load_graph, typing_nodes, create_manuG, partition_G, make_edge_relation, add_data_to_quotient
import networkx as nx
from collections import defaultdict
import copy
TEMP_MEMORY = {}


def sign2node(G, sign):
    for node, data in G.nodes(data=True):
        #print(data)
        if data['sign'] == sign:
            return node
    return None

def node2sign(G, node):
    return G.nodes[node]['sign']

def list_n2s(G, nodes):
    return [node2sign(G, node) for node in nodes]


def count_pattern(G, pattern, node_match, edge_match=None):
    matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern, node_match=node_match)
    #print(123, matcher)
    return list(matcher.subgraph_isomorphisms_iter())

def count_repetitions(G, pattern, node_match, edge_match=None):
    matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern, node_match=node_match)
    repited = []
    for iso in matcher.subgraph_isomorphisms_iter():
        X = None
        correct = True
        for node in iso:
            if X is None:
                X = G.nodes[node]['sign']
            elif G.nodes[node]['sign'] == X:
                repited.append(iso)
    return repited



def split_pattern(pattern, sign):
    # Find the node with the given sign
    node = sign2node(pattern, sign)
    if node is None:
        raise ValueError(f"No node with sign '{sign}' found in the pattern.")
    node_set = set(pattern.nodes())
    G_1_2 = nx.subgraph(pattern, node_set - {node})
    setG1, setG2 = nx.weakly_connected_components(G_1_2)
    G1 = nx.subgraph(pattern, setG1)
    G2 = nx.subgraph(pattern, setG2)
    return G1, G2, node

def check_path_between_components(G, g1, g2):
    for node in g1:
        for node2 in g2:
            if node == node2:
                return (node, node2) in G.edges()
            if nx.has_path(G, node, node2):
                return True
    return False


def count_delay_pattern(G, pattern, node_match, edge_match=None):
    g1, g2, n = split_pattern(pattern, '$*Any')
    m1 = count_pattern(G, g1, node_match, edge_match)
    m2 = count_pattern(G, g2, node_match, edge_match)
    # print(m1, m2)
    possible_compressions = []
    for iso1 in m1:
        for iso2 in m2:
            if check_path_between_components(G, iso1.keys(), iso2.keys()):
                #print(iso1, iso2)
                possible_compressions.append((iso1, iso2))
    return possible_compressions




start_pattern = nx.DiGraph(sign='$s')
start_pattern.add_node(0, id=0, sign='s', type='state', parent='no_parent')
#start_pattern.add_node(1, sign=0, type='action')

repited_pattern = nx.DiGraph()
repited_pattern.add_node(0, id=0, sign=None, type='state')
repited_pattern.add_node(1, id=1, sign=None, type='state')
repited_pattern.add_edge(0, 1)

Any_pattern = nx.DiGraph()
Any_pattern.add_node(0, id=0, sign=None, type='state')
Any_pattern.add_node(1, id=1, sign='$Any', type='state')
Any_pattern.add_node(1, id=2, sign=None, type='state')

Anys_pattern = nx.DiGraph()
Anys_pattern.add_node(0, id=0, sign=None, type='state')
Anys_pattern.add_node(1, id=1, sign='$*Any', type='state')
Anys_pattern.add_node(2, id=2, sign=None, type='state')

def create_node_matcher(G, pattern, TEMP_MEMORY=TEMP_MEMORY):
    def node_match(gn1, pn2):
        if pn2['sign'] == '$Any':
            return True
        #print('sp', gn1, pn2)
        if (pn2['sign'] is not None) and \
                    (gn1['sign'] == pn2['sign']):
            if pn2['parent'] == 'no_parent':
                return G.in_degree(gn1['id']) == 0
            #elif pn2['parent']:
            #
            return True
        if (pn2['sign'] is None) and (gn1['type'] == pn2['type']):
            return True
        return False
    return node_match














def transform_G(G, pattern, count):
    # print(pattern, pattern.nodes(data=True))
    pattern_sign = pattern.graph['sign']
    pattern_type = 'pattern'
    if 'type' in pattern.graph:
        pattern_type = pattern.graph['type']
    node_table, name_table = partition_G(G, count, pattern_sign, pattern_type=pattern_type)
    edge_relation = make_edge_relation(G)
    newG = nx.quotient_graph(G, node_table, edge_relation=edge_relation)  # , node_data=node_data)
    add_data_to_quotient(newG, name_table)
    return newG


def unpack_frozenset(nested_frozenset):
    # Base case: if the frozenset contains a single element that is not a frozenset, return it
    if len(nested_frozenset) == 1:
        element = next(iter(nested_frozenset))
        if isinstance(element, frozenset):
            return unpack_frozenset(element)
        else:
            return frozenset([element])
    else:
        return nested_frozenset
        #raise ValueError("The frozenset does not contain exactly one element.")

def compress_G(Small_G):
    newG = copy.deepcopy(Small_G)
    for node in Small_G.nodes():
        n_sign = Small_G.nodes[node]['sign']
        #print(n_sign)
        spattern = nx.DiGraph(sign=n_sign)
        spattern.add_node(0, id=0, sign=n_sign, type='state', parent=None)

        s_count = list(count_pattern(newG, spattern, node_match=create_node_matcher(Small_G, spattern)))
        #print('s:', s_count)
        newG = transform_G(newG, spattern, s_count)
        newG = recoverG(newG)
    return newG

def recoverG(G):
    newG = nx.DiGraph()
    prev_node2recover = {}
    for node, data in G.nodes(data=True):
        #print('r', node, data)
        rec_node = unpack_frozenset(node)
        newG.add_node(rec_node, **data)
        prev_node2recover[node] = rec_node
    for edge in G.edges(data=True):
        #print(edge[0], edge[1], edge[0] in newG, edge[1] in newG)
        e1, e2 = prev_node2recover[edge[0]], prev_node2recover[edge[1]]
        newG.add_edge(e1, e2, weight=edge[2]['weight'])
    return newG


if __name__ == '__main__':
    G = load_graph('test_graph')
    H_list = list(nx.weakly_connected_components(G))
    # Small_G = nx.compose_all([G.subgraph(H) for H in H_list[:20]])
    Small_G = nx.DiGraph()
    for comp_g in H_list[2:20]:
        Small_G = nx.disjoint_union(Small_G, G.subgraph(comp_g))
    print(len(G), len(Small_G))
    typing_nodes(Small_G)
    print(G.nodes(data=True))
    print(G.edges(data=True))
    print(Small_G.nodes(data=True))
    #visualise_sign_graph(Small_G)
    #for node in Small_G.nodes():
    #    Small_G.nodes[node]['id'] = node
    start_count = list(count_pattern(Small_G, start_pattern, node_match=create_node_matcher(Small_G, start_pattern)))
    print('start', start_count)
    # Do not need MCTS from pattern.
    # newG = nx.quotient_graph(Small_G, [s.keys() for s in start_count])
    # #visualise_sign_graph(newG)
    # print(newG.nodes(data=True))
    # print(newG.edges(data=True))
    #
    # for node in newG.nodes():
    #     newG.nodes[node]['sign'] = start_pattern.graph['sign']
    # visualise_sign_graph(newG)
    # How make mcts? Do we need other nodes?

    #---------Repited pattern----------------
    # Small_G = create_manuG()
    # print(list(count_repetitions(Small_G, repited_pattern, node_match=create_node_matcher(Small_G, repited_pattern))))
    # #---------Any* pattern----------------
    # g1, g2, n = split_pattern(Anys_pattern, '$*Any')
    # #print(g1.nodes(data=True), g2.nodes(data=True))
    # possible_compressions = count_delay_pattern(Small_G, Anys_pattern, node_match=create_node_matcher(Small_G, Anys_pattern))
    # print(possible_compressions)

    # -------Just some graph spaces and find desire node.

        #print(newG.nodes(data=True))
    #visualise_sign_graph(newG)

    # find shortest path from b to c_1
    def find_shortest_path_sign(G, start_sign, end_sign):
        start = sign2node(G, start_sign)
        end = sign2node(G, end_sign)
        return nx.shortest_path(G, start, end)

    newG = compress_G(Small_G)
    short_path = find_shortest_path_sign(newG, 'p_1_0', 's')
    print(list_n2s(newG, short_path))


