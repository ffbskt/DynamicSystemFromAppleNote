import networkx as nx
import numpy as np
from collections import defaultdict

def list_in_list(l, sub):
    for i in range(len(l) - len(sub)):
        if l[i:i + len(sub)] == sub:
            return True
    return False

def find_real_best_pattern(env, sub_pattern=['p_0_0', 'p_0_1']):
    env.replay_buffer.sort(key=lambda x: x[0], reverse=True)
    pattern_score = defaultdict(list)

    for trajectory in env.replay_buffer:
        if list_in_list(trajectory[1], sub_pattern):
            pattern_score[tuple(trajectory[1])].append(trajectory[0])
    print('ps', pattern_score)
    critery = lambda x: np.mean(x[1]) + min(5, len(x[1]))/5
    critery = lambda x: np.mean(x[1])
    return sorted(pattern_score.items(), key=critery, reverse=True)


def check_path_existence(G, path):
    # Iterate through each pair of consecutive nodes in the path
    for i in range(len(path) - 1):
        # Check if there is an edge from the current node to the next node
        if not G.has_edge(path[i], path[i + 1]):
            # If any edge is missing, the path does not exist
            return False
    # If all edges exist, the path exists
    return True


def apply_pattern(env, pattern):
    # if pattern in env.G: # check from s, or isomorph.
    # tp_0 new pattern link node tp_ssptp == 1 else 0.
    G = env.G
    pat_name = ''.join(pattern)
    if pat_name in G.nodes:
        return
    if 'tp_0' not in G.nodes:
        G.add_node('tp_0', type='tr', sign=0)
        G.add_edge('s', 'tp_0')
    if check_path_existence(G, pattern):
        pat_name += '*'
        G.add_node(pat_name, type='patt', sign=1)
        G.add_edge('tp_0', pat_name)
        G.add_edge(pat_name, pattern[-1])
    else:
        # Negative pattern ?? does it needed?
        # Only for 3 step memory graph. Or additional complex pattern.
        G.add_node(pat_name, type='patt', sign=0)
        G.add_edge('tp_0', pat_name)
        G.add_edge(pat_name, 's')


# class Pattern():
#     def __init__(self, patterns):
#         self.best_patterns = []
#         self.candidates = patterns
#         self.cur_patterns = []
#
#     def get_best_pattern(self, n):
#         return self.best_patterns[:n]
#
#     def count(self, state, action, reward, done):
#         dict_with_patterns [str(self.cur_patterns)]









