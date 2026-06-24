import networkx as nx
import graphviz
from collections import defaultdict
import sys
import numpy as np

# Add the folder to the Python path
sys.path.append(r'C:\Users\Denis\PycharmProjects\AI8isomorph\venv\Graph')
from GraphTransformation import NodeCollection
np.random.seed(1)


def print_G(G):
    for n1, n2, data in G.edges(data=True):
        print(G.nodes[n1], G.nodes[n2], data)

def find_isomorphisms(G, pattern_base, node_match=None, edge_match=None):
    return nx.algorithms.isomorphism.GraphMatcher(
        G, pattern_base, node_match=node_match, edge_match=edge_match).subgraph_isomorphisms_iter()

def node_match(node, pattern_node):
    #print('sss', node['sign'], pattern_node)
    return node['sign'] == pattern_node['sign']

def node_match_type(node, pattern_node):

    return node['type'] in pattern_node['type']

def edge_match(edge, pattern_edge):
    return True

def count_concret_pattern(G, NC, pattern, node_match=None, edge_match=None):
    all_pattern_nodes = set()
    for _, pn in pattern.nodes(data=True):
        g_indexes = NC.sign2nodes[pn['sign']]
        all_pattern_nodes = all_pattern_nodes.union(g_indexes)
    sub_G = G.subgraph(all_pattern_nodes)
    matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern)
    isomorphisms = find_isomorphisms(sub_G, pattern, node_match=node_match, edge_match=edge_match)
    return list(isomorphisms)

# def count_any_pattern(G, pattern, node_match=node_match_type, edge_match=None):
#     matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern, node_match=node_match, edge_match=edge_match)
#     return list(matcher.subgraph_isomorphisms_iter())



class Agent:
    def __init__(self, *args, **kwargs):
        self.G = nx.DiGraph()
        # self.prev_states = []
        self.NC = NodeCollection() # node data : 'type', 'sign', 'word', 'intensity', 'coordinate'
        self.prev_state_id = None # real state.
        self.im_states = [] # abstract states high pattern hirarchy
        self.concrete_im_state = None # low pattern hirarchy equal prev_state_id
        self.start = self.__add_node({'sign': 'save', 'type': '0_abstract'})
        self.CompressGraph = CompressGraph(self.G, node_match_type)
        self.pattern_score = {}
        self.alpha = kwargs['alpha'] or 0.1
        self.gamma = kwargs['gamma'] or 0.9

    def choose_action(self, state):
        # find state, then go up till max hirarachi, and find best qvalue.
        # When pointer come to the pattern full pattern will checked - is it exist in concrete sample
        # Choose, max or mean of qvalues for next step.
        # Go down if it needed to check best qvalue of down pattern then go up,
        # including previous high pattern link...

        # nodes = self.NC.sign2nodes[state[0]]
        # for neigh in nodes:
        #     for ch in self.G.successors(neigh):
        #         if self.G.nodes[ch]['type'] == 'pattern1':
        #             print(state[0], neigh, self.G.nodes[ch])
        # --------------------------------------------
        for state_node in self.NC.sign2nodes[state[0]]:
            # find upper graphs
            for pattern_state in self.G.successors(state_node):
                if 'type' in self.G.edges[state_node, pattern_state] \
                        and self.G.edges[state_node, pattern_state]['type'] == 'up_hirarachi':
                    print('up', state_node, state[0])
                    print(pattern_state, self.G.nodes[pattern_state])
                #if self.G.nodes[pattern_state]['type'] == 'pattern1':
                #    print('pattern', state_node, state[0])
                #    print(pattern_state, self.G.nodes[pattern_state])


        #    options = find_all_patterns(self.im_state, self.G, self.NC)
        #     options = compare_opt(self.curent_option, options)
        #     opt = choose_best_option(options)
        #     opt_to_action(opt, self.G)
        #     self.curent_option = opt
        #     save_to_graph(self.curent_option)


        return np.random.choice(4)


    def save(self, state, action, reward, next_state, done=False):
        """
        Create a straight line graph
        """
        if self.prev_state_id is None:
            self.prev_state_id = self.__add_node({'sign': state, 'type':'state', 'rew':0})
            self.G.add_edge(self.start, self.prev_state_id, type='start')
        # add action node
        id = self.__add_node({'sign': action, 'type':'action'})
        self.G.add_edge(self.prev_state_id, id, type='action')
        self.prev_state_id = id
        # add next state node
        id = self.__add_node({'sign': next_state, 'type':'state', 'rew': reward})
        self.G.add_edge(self.prev_state_id, id, type='next_state')
        self.prev_state_id = id
        # add reward node
        id = self.__add_node({'sign': reward, 'type':'reward'})
        self.G.add_edge(self.prev_state_id, id, type='reward')

        if done:
            self.prev_state_id = None

    def __add_node(self, node_data):
        id = self.NC.add_new_node(node_data)
        self.G.add_node(id, **node_data)
        #self.G.nodes[id]['qv'] = 0
        return id

    def update(self, pattern, sub_types=None):
        """
        Find patterns only in same type of nodes.
        :param pattern:
        :param sub_types:
        :return:
        """
        subG = self.G
        if sub_types is None:
            sub_types = []
            for _, data in pattern.nodes(data=True):
                sub_types.extend(data['type'])
        sub_nodes = []
        for sub_type in sub_types:
            sub_nodes.extend(self.NC.type2nodes[sub_type])
        subG = self.G.subgraph(sub_nodes)

        # Compress and add new pattern graph
        newG, absent_edges = self.CompressGraph.create_new_pattern_graph(subG, pattern)
        #print('as', newG.nodes(data=True), absent_edges)
        patternG_indexes = self.add_new_graph(newG, absent_edges)
        if patternG_indexes in self.pattern_score:
            self.pattern_score[pattern][1].union(patternG_indexes)
        else:
            self.pattern_score[pattern] = (0, set(patternG_indexes))


    def propogate_qvalue(self):
        for node in self.G:
            reward = 0 # it is possible the agent make own reward.
            if self.G.nodes[node]['type'][:4] == 'patt': # sTUPID Fix
                reward = self.G.nodes[node]['reward']
            next_max = -np.inf
            for child in self.G.successors(node):
                #print('sx', node, child, self.G.nodes[child])
                if self.G.nodes[child]['type'] == 'reward':
                    reward += self.G.nodes[child]['sign']
                if self.G.nodes[child]['qv'] > next_max:
                    next_max = self.G.nodes[child]['qv']
            if next_max == -np.inf:
                next_max = 0
            # print('qq', self.G.nodes[child]['type'], reward, next_max, (1 - self.alpha) * self.G.nodes[node]['qv'] + self.alpha * (reward + self.gamma * next_max))
            self.G.nodes[node]['qv'] = (1 - self.alpha) * self.G.nodes[node]['qv'] + self.alpha * (reward + self.gamma * next_max)

    def add_new_graph(self, newG=None, absent_edges=[]):
        """
        Linked newG to the main graph. And reindexed nodes.
        :param newG: Compressed by pattern graph
        :param absent_edges: edges between newG and main graph indexes
        :return: new nodes indexes of new G
        """
        if newG is None:
            newG = self.newG
        new2joined = {}
        for node, data in newG.nodes(data=True):
            if 'down_nodes' not in data:
                data['down_nodes'] = {}
            down_nodes = data['down_nodes']
            del data['down_nodes']
            ind = self.__add_node(data)
            new2joined[node] = ind
            for n in down_nodes:
                self.G.add_edge(n, ind, type='up_hirarachi')
                #print('add', n, ind)
        for edge in newG.edges(data=True):
            n1, n2, data = edge
            self.G.add_edge(new2joined[n1], new2joined[n2], **data)
        for edge, data in absent_edges:
            pat_node, unlinked_node = edge
            pat_node_new_ind = new2joined[pat_node]
            if edge not in self.G.edges:
                data['count'] = 1
                self.G.add_edge(pat_node_new_ind, unlinked_node, **data)
            else:
                self.G.edges[edge]['count'] += 1
            #print(edge)
        return new2joined.values()


class CompressGraph:
    def __init__(self, G, match_func):
        self.G = G
        self.match_func = match_func
        self.gamma = 0.9

    def __count_any_pattern(self, G, pattern, edge_match=None):
        matcher = nx.algorithms.isomorphism.DiGraphMatcher(G, pattern, node_match=self.match_func, edge_match=edge_match)
        return list(matcher.subgraph_isomorphisms_iter())

    def __create_node_pattern(self, G, match):
        node_id = ''
        neigbours = set()
        for k in match:
            if node_id:
                node_id += '^' + str(G.nodes[k]['sign'])
            else:
                node_id = str(G.nodes[k]['sign'])
            neigbours = neigbours.union(set(G.successors(k)))
        return node_id, neigbours.difference(match)

    # def __count_reward_from_pattern(self, G, match):
    #     reward = 0
    #     for k in match:
    #         for r_node in G.successors(k):
    #             if G.nodes[r_node]['type'] == 'reward':
    #                 reward += G.nodes[r_node]['sign']
    #     return reward

    def add_edge(self, e, data=None):
        if data is None:
            data = {}
        data['count'] = 1
        if e not in self.newG.edges:
            self.newG.add_edge(e[0], e[1], **data)
        else:
            self.newG.edges[e]['count'] += 1

    def create_new_pattern_graph(self, G, pattern_base):
        self.newG = nx.DiGraph()
        counter = self.__count_any_pattern(G, pattern_base)

        candidates_to_link = defaultdict(list)
        linked_keys = set()
        prev_nodes = set()
        for match in counter:
            if set(match.keys()) & prev_nodes:
                continue
            else:
                prev_nodes = prev_nodes.union(set(match.keys()))
            # add node
            pat_node_id, out_neigbours = self.__create_node_pattern(G, match)
            if pat_node_id in self.newG.nodes:
                self.newG.nodes[pat_node_id]['count'] += 1
            else:
                self.newG.add_node(pat_node_id, sign=pat_node_id, count=1, type='pattern1', down_nodes=set())
            for n in out_neigbours:
                candidates_to_link[n].append(pat_node_id)
            self.newG.nodes[pat_node_id]['down_nodes'] |= set(match.keys())
            #self.newG.nodes[pat_node_id]['reward'] += self.__count_reward_from_pattern(G, match)
            #print(pat_node_id, self.__count_reward_from_pattern(G, match))
            # add edge
            for k in match:
                # pat_node_id->node_id link between curent and privious patterns.
                if k in candidates_to_link:
                    linked_keys.add(k)
                    for node_id in candidates_to_link[k]:  # add edges to our node
                        self.add_edge((node_id, pat_node_id))
        absent_edges = []
        for unlinked_nodes in set(candidates_to_link).difference(linked_keys):
            for pattern_node in candidates_to_link[unlinked_nodes]:
                data = {'type': 'unlinked_nodes'}
                absent_edges.append([(pattern_node, unlinked_nodes), data])

        self.propagate_qval(G, self.newG, absent_edges)
        # print('newGprint', self.newG.nodes(data=True), absent_edges)
        return self.newG, absent_edges

    def propagate_qval(self, mainG, newG, absent_edges):
        for pat_node in newG:
            reward = 0
            for down_node in newG.nodes[pat_node]['down_nodes']:
                if mainG.nodes[down_node]['type'] == 'state':
                    reward += mainG.nodes[down_node]['rew']

            for edge_absent in absent_edges:
                if edge_absent[0][0] != pat_node:
                    continue
                unlinked_node = edge_absent[0][1]
                if mainG.nodes[unlinked_node]['type'] == 'state':
                    reward += mainG.nodes[unlinked_node]['rew']
            newG.nodes[pat_node]['qv'] = reward

        # Recalculate qvalues by add max child qvalue
        # We add reward from unlinked nodes and recalculated qvalue between new patterns

        for pat_node in newG:
            next_max = self.get_max_child_qv(newG, pat_node)
            newG.nodes[pat_node]['qv'] = newG.nodes[pat_node]['qv'] + self.gamma * next_max

        # for pat_node in newG:
        #     next_max = self.get_max_child_qv(newG, pat_node)
        #     newG.nodes[pat_node]['qv'] = newG.nodes[pat_node]['qv'] + self.gamma * next_max
        #     print('++', newG.nodes[pat_node], next_max)
        return newG

    def get_max_child_qv(self, G, node):
        next_max = -np.inf
        for child in G.successors(node):
            if child != node and G.nodes[child]['type'] in ['pattern1', 'state']:
                if G.nodes[child]['qv'] > next_max:
                    next_max = G.nodes[child]['qv']
        if next_max == -np.inf:
            next_max = 0
        return next_max

if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt
    from Environment import GEnv, create_img_list, image_generator

    def train(agent, env, episodes=10000, patterns=[]):
        episode_list = []
        reward_list = []
        # Training loop
        r = 0
        for i in range(episodes):  # 1000000):
            # print('qq', env.reset())
            state = env.reset()
            done = False
            e = 0

            while not done:
                action = agent.choose_action(state)
                next_state, reward, done, info = env.step(action)
                # if isinstance(agent, QLearningAgent):
                #    print('eeee', reward, action, state, agent.qt.q_table[state], i)
                #print(state, action, reward, next_state)
                agent.save(state[0], action, reward, next_state[0], done)
                #agent.update()
                state = next_state
                e += 1
                r += reward
            episode_list.append(e)
            t = int(np.sqrt(episodes))
            if i % 10 == 0: # t
                # print(f'Episode {i}, reward: {np.mean(reward_list[-30:])}, steps: {e}, epsilon: {agent.epsilon}')
                # print(agent.q_table['p_0_0'])
                #if agent.epsilon > 0.1:
                #    agent.epsilon *= 0.95
                reward_list.append(r / 10) # / t)
                r = 0

        return episode_list, reward_list, agent


    def plot_graph(G, type=None):
        """
        Plot the graph with nodes of type 'next_state' on one horizontal line and other nodes on a second horizontal line.
        Each node is labeled by its 'sign' attribute.

        :param G: NetworkX graph object
        """
        # Position nodes based on their type
        if type is not None:
            type_nodes = [node for node, data in G.nodes(data=True) if data['type'] in type]
            G = G.subgraph(type_nodes)
        pos = {}
        y_offset = 0.1  # Vertical offset for non-'next_state' nodes
        x_str_pos = 0
        for node, data in G.nodes(data=True):
            posx = node
            if isinstance(node, str):
                x_str_pos += 1
                posx = x_str_pos
            #print(node, data)
            if data['type'] == 'state':
                pos[node] = (posx, 1)  # Position 'next_state' nodes on y=1
            else:
                pos[node] = (posx, 1 - y_offset+ np.random.rand()*0.01)  # Position other nodes on y=1-y_offset

        # Draw the graph
        types_colors = {'action': 'red', 'state': 'blue', 'reward': 'yellow',
                        'pattern1': 'green'}
        # Use the mapping to set node colors based on their 'type' attribute
        node_colors = [types_colors[data['type']] for node, data in G.nodes(data=True)]

        nx.draw(G, pos, with_labels=True, labels={node: data['sign'] for node, data in G.nodes(data=True)},
                node_color=node_colors,
                node_size=500, font_size=10, font_weight='bold')

        # Show the plot
        plt.show()





    n = 1
    images, labels = create_img_list(n, image_generator=image_generator, size=[2, 1])
    env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'])
    agent = Agent(4, alpha=0.1, gamma=0.9, epsilon=0.5, mem_size=0)

    episode_list, reward_list, agent = train(agent, env, episodes=2)
    pattern_base = nx.DiGraph()
    pattern_base.add_node('s', sign='s')
    pattern_base.add_node('s', type=['state', 'action'])
    print('pattern 1', pattern_base.nodes(data=True))
    pattern_base2 = nx.DiGraph()
    pattern_base2.add_nodes_from([(1, {'type': ['state', 'action', 'reward']}), (0, {'type': ['state', 'action']})])
    pattern_base2.add_edge(1,0)
    print('pattern 2', pattern_base2.nodes(data=True))
    agent.update(pattern_base2)
    print_G(agent.G)
    #nx.draw(env.G, with_labels=True)
    #plt.show()
    plot_graph(agent.G, type=['pattern1', 'state', 'action', 'reward'])

    # ____________Test update___________________
    G = nx.DiGraph()
    G.add_node(0, sign='s', type='state')
    G.add_node(1, sign=1, type='action')
    G.add_node(2, sign=0.1, type='reward')
    G.add_node(3, sign='a', type='state')
    G.add_node(4, sign=1, type='action')
    agent.G = G
    agent.NC = NodeCollection()
    agent.update(pattern_base)
    #xx
    agent.update(pattern_base2)
    agent.propogate_qvalue()

    print('--------------')
    #print(agent.pattern_score)
    #plot_graph(agent.G, type=['state', 'action', 'pattern1'])
    episode_list, reward_list, agent = train(agent, env, episodes=2)
    xx


    #print_G(agent.G)
    # plot_graph(agent.G, type=['pattern1'])



    agent.G.nodes[6]['type'] = 19
    print(agent.NC[6])
    print(agent.NC.nodes_collection)
    print(agent.G.edges(data=True))


#newG, not_linked = create_new_pattern_graph(counter, agent)
#print(newG.nodes(data=True), not_linked)
#print(newG.edges(data=True))
#nx.draw(agent.G, with_labels=True)
#plt.show()
#plot_graph(agent.G, type=['pattern1'])
# for n in not_linked:
#     print(n, agent.G.nodes[n])

G = nx.DiGraph()

# Add nodes with a 'sign' attribute
nodes_with_signs = {
    1: {'sign': 'a', 'type': 'state'},
    2: {'sign': 'b', 'type': 'state'},
    3: {'sign': 'c', 'type': 'state'},
    4: {'sign': 'd', 'type': 'state'},
    6: {'sign': 'u', 'type': 'done'},
    5: {'sign': 2, 'type': 'reward'}
}

G.add_nodes_from(nodes_with_signs.items())

# Add edges
#edges = [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'u'), ('c', 'w')]
edges = [(1, 2), (2, 3), (3, 4), (4, 6), (3, 5)]
G.add_edges_from(edges)


# plot_graph(G)
# #plt.show()
#
# CG = CompressGraph(G, node_match_type)
# nG, not_linked = CG.create_new_pattern_graph(G, pattern_base2)
#
# print(nG.nodes(data=True), not_linked)
# plot_graph(nG)