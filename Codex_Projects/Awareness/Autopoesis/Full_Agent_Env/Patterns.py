import networkx as nx
import numpy as np
from collections import defaultdict

def softmax(x):
    """Compute softmax values for each set of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def add_pattern(env, pattern, rule, activation=lambda x: np.all(x)):
    # find isomorphic subgraph in env.G
    # if found apply rule
    G = env.G
    if 'tp_0' not in G.nodes:
        G.add_node('tp_0', type='transition', sign=0)
        G.add_edge('s', 'tp_0')
    iso = nx.algorithms.isomorphism.GraphMatcher(G, pattern)
    iso = list(iso.subgraph_isomorphisms_iter())
    for subgraph in iso:
        if rule(*list(subgraph.keys())):
            head_node = f"q_{env.last_pattern_indx}"
            env.last_pattern_indx += 1
            G.add_node(head_node, type='pattern', sign=0, activation=activation)
            G.add_edge(list(subgraph.keys())[0], head_node, type='propagation')
            G.add_edge(list(subgraph.keys())[1], head_node, type='propagation')
            G.add_edge('tp_0', head_node, type='path')
            for node in G.nodes:
                if G.nodes[node]['type'] == 'class':
                    G.add_edge(head_node, node)





def horisontal_path(G, subgraph):
    # horisontal path in image
    reverse_sub = {v: k for k, v in subgraph.items()}
    if G.nodes[reverse_sub[0]]['type'] == 'pixel' and G.nodes[reverse_sub[1]]['type'] == 'pixel':
        i0, j0 = reverse_sub[0].split('_')[1:]
        i1, j1 = reverse_sub[1].split('_')[1:]
        if i0 == i1 and int(j0) + 1 == int(j1):
            return True
    return False

def simple_hor(n1, n2):
    try:
        i0, j0 = n1.split('_')[1:]
        i1, j1 = n2.split('_')[1:]
        if i0 == i1 and int(j0) + 1 == int(j1):
            return True
    except:
        pass
    return False

def create_pattern(env, agent):
    # All possible by buffer.
    """
    This function put patterns from replay buffer to graph with stats on edges.

    1) change generalization - from just action [1,2,2,2]
                                    to act + state [1,2,3,p1,p2,p3]] (star/no star)
                                    to act + state + neighbour or other obs info
                                    to self state + act...
    2) Touch another pattern and checck by multiple pathes that should converge.
       For example if pattern do not lead to reward it should possible to move
       inside pattern and check step by step or get additional information.

    :param env:
    :param agent:
    :return:
    """

    G = nx.DiGraph()
    for trajectory in env.replay_buffer:
        rew = trajectory[0]
        prev_state = None
        for i, state in enumerate(trajectory[1]):
            if i > 0 and (prev_state, state) in G.edges:
                G.edges[prev_state, state]['weight'].append(rew)
            elif i > 0:
                G.add_edge(prev_state, state, weight=[rew])
            prev_state=state
    for edge in G.edges:
        G.edges[edge]['mean'] = np.round(np.mean(G.edges[edge]['weight']), 2)
        G.edges[edge]['std'] = np.round(np.std(G.edges[edge]['weight']), 2)
        G.edges[edge]['n_samples'] = len(G.edges[edge]['weight'])
        G.edges[edge]['max'] = np.round(np.max(G.edges[edge]['weight']), 2)

        #if G.edges[edge]['weight'] < 0:
        #    G.remove_edge(*edge)
    return G


def add_edge(G, edge):
    if edge in G.edges:
        G.edges[edge]['weight'] += 1
    else:
        G.add_edge(*edge, weight=1)

def st_act_trajectories(env):
    st_act_trajectories = []
    for trajectory in env.replay_buffer:
        st_act = []
        for t, state in enumerate(trajectory[1]):
            if t > 0:
                st_act.extend(('a' + str(trajectory[2][t-1]), state))
            else:
                st_act.append(state)
        st_act_trajectories.append(st_act)
    return st_act_trajectories

def merge_trajectories(trajectorys, n=2, delimetr='|'):
    # TODO i should start from 0 to n and this will be all different trajectories
    all_merged = defaultdict(list)
    for trajectory in trajectorys:
        for k in range(n):
            merged = []
            if k != 0:
                merged = [delimetr.join(trajectory[0:k])]
            i = k # TODO 0 - n merged []
            while i < len(trajectory):
                merged.append(delimetr.join(trajectory[i:i+n]))
                i += n
            all_merged[k].append(merged)
    return all_merged

def trajectory_to_graph(trajectorys):
    G = nx.DiGraph()
    for trajectory in trajectorys:
        for i, state in enumerate(trajectory):
            if i > 0:
                add_edge(G, (trajectory[i-1], state))
    return G

def add_reward(env, trajectorys):
    G = nx.DiGraph()
    for n, trajectory in enumerate(trajectorys):
        rew = env.replay_buffer[n][3]
        j = 0
        for i, state in enumerate(trajectory):
            if i > 0:
                add_edge(G, (trajectory[i - 1], state))
            # find a in trajectory and j += 1
            try:
                ind = trajectory[i-1][j:].index('a')
                while ind > 0 and j < len(rew):
                    ind = trajectory[i - 1][ind:].index('a')
                    add_edge(G, (trajectory[i-1], rew[j]))
                    print(j, rew, ind, trajectory[i-1])
                    j += 1
            except ValueError:
                pass
    return G


def action_graph(env, agent):
    G = nx.DiGraph()
    for trajectory in env.replay_buffer:
        rew = trajectory[0]
        prev_state = None
        state_act = []
        prev_node = None
        for t, state in enumerate(trajectory[1]):
            if prev_node:
                action = 'a' + str(trajectory[2][t-1])
                rew = trajectory[3][t-1]
                add_edge(G, (prev_node, action))
                add_edge(G, (action, state))
                add_edge(G, (action, rew))
            prev_node = state
    return G

def list_in_list(l, sub):
    for i in range(len(l) - len(sub)):
        if l[i:i + len(sub)] == sub:
            return True
    return False

def find_real_best_pattern(env, pattern=['p_0_0', 'p_0_1']):
    env.replay_buffer.sort(key=lambda x: x[0], reverse=True)
    pattern_score = defaultdict(list)

    for trajectory in env.replay_buffer:
        if list_in_list(trajectory[1], pattern):
            pattern_score[tuple(trajectory[1])].append(trajectory[0])
    print('ps', pattern_score)
    return sorted(pattern_score.items(), key=lambda x: np.mean(x[1]) + 2/(len(x[1])), reverse=True)



class tree_Qtable:
    """
    maintain tree with max value in nodes:
    + sasapas - count previous repeated states
    """
    pass

class pattern_Qtable:
    def __init__(self, action_space, alpha=0.5, gamma=0.6):
        self.q_table = defaultdict(lambda: np.zeros(action_space))



if __name__ == '__main__':
    class TestEnv:
        def __init__(self, G=None, last_pattern_indx=0):
            self.G = G
            self.last_pattern_indx = last_pattern_indx

    G = nx.DiGraph()
    G.add_node('s', type='start', sign=0)
    G.add_node('p_0', type='pixel', sign=1)
    G.add_node('p_1', type='pixel', sign=0)
    G.add_edge('s', 'p_0')
    G.add_edge('p_0', 'p_1')
    env_test = TestEnv(G)
    pattern = nx.DiGraph()
    pattern.add_node(0, type='pixel', sign=1)
    pattern.add_node(1, type='pixel', sign=0)
    pattern.add_edge(0, 1)
    add_pattern(env_test, pattern, rule=simple_hor, activation=lambda x: int(np.all(x)))
    print(G.nodes(data=True))
    print(G.edges(data=True))
    print(G.edges['s', 'p_0'])
