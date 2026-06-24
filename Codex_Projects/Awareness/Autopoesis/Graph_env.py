import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import time
from collections import defaultdict
from copy import deepcopy


def create_G(n_nodes=8, w=1):
    G = nx.Graph()
    G.add_nodes_from([(i, {
        'activation': np.tanh,
        'potential': 0.3 * np.random.rand(),
        'buffer': [],
        'local': [],
        'signal': 0,
        'energy': 0
    }) for i in range(n_nodes)])
    G.add_edges_from([(i, j,
                       {'weight': w,
                        'counter': 0,
                        }) for i in range(n_nodes) for j in range(n_nodes) if i != j],
                     )
    return G

class Agent:
    id_counter = 0
    def __init__(self, energy=0.3, exploration=None):
        self.id = Agent.id_counter
        Agent.id_counter += 1
        self.energy = energy

    def move(self, obs):
        return np.random.choice(obs)

    def __repr__(self):
        return f'Ag{self.id}'

class MemAgent(Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory = defaultdict(lambda : defaultdict(int))
        self.exploration = 0.1 if 'exploration' not in kwargs else kwargs['exploration']

    def move(self, obs):
        if obs[-1] not in self.memory or np.random.rand() < self.exploration:
            a = super().move(obs)
            self.memory[obs[-1]][a] += 1
            return a
        else:
            prob = np.array([self.memory[obs[-1]][a] for a in self.memory[obs[-1]]])
            prob = prob / np.sum(prob)
            a = np.random.choice(list(self.memory[obs[-1]]), p=prob)
            self.memory[obs[-1]][a] += 1
            return a

    def __repr__(self):
        return f'MAg{self.id}'

class QLearningAgent:
    def __init__(self, state_space, action_space, alpha=0.1, gamma=0.6, epsilon=0.1):
        self.state_space = state_space
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((state_space, action_space))
        self.prev_state = None
        self.prev_action = None

    def move(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_space)
        else:
            return np.argmax(self.q_table[state])
        self.prev_state = state
        self.prev_action = action

    def update(self, reward, next_state):
        old_value = self.q_table[state, action]
        next_max = np.max(self.q_table[next_state])
        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        self.q_table[state, action] = new_value

    def __repr__(self):
        return f'QLAg'



class Environment:
    """
    Graph and rules of move and graph changes that stable.
    Something like a form.
    """
    def __init__(self, G):
        self.G = G

    def put_input_vector(self, vector, nodes):
        for node, s in zip(nodes, vector):
            self.G.nodes[node]['signal'] = s

    def _give_energy(self, signal_decay=0.4):
        for node in self.G.nodes:
            if self.G.nodes[node]['signal'] > 0:
                for agent in self.G.nodes[node]['local']:
                    agent.energy += self.G.nodes[node]['signal']
                    self.G.nodes[node]['signal'] *= signal_decay
                if self.G.nodes[node]['signal'] < 0.1:
                    self.G.nodes[node]['signal'] = 0

    def _try_to_move(self, agent, node, desirable_position, decay_energy=0.11):
        if desirable_position == node:
            agent.energy = max(0, agent.energy - decay_energy)
            return
        path_w = self.G.edges[node, desirable_position]['weight']
        counter = self.G.edges[node, desirable_position]['counter']
        if path_w > counter:
            self.G.nodes[node]['local'].remove(agent)
            self.G.nodes[desirable_position]['buffer'].append(agent)
            agent.energy = max(0, agent.energy - decay_energy)
            self.G.edges[node, desirable_position]['counter'] += 1
        else:
            agent.energy = max(0, agent.energy - decay_energy)

    def _agent_step(self, node):
        if len(self.G.nodes[node]['local']) > 0:
            for agent in self.G.nodes[node]['local']:
                obs = list(self.G.neighbors(node))
                obs.append(node)
                desirable_position = agent.move(obs)
                #if node != desirable_position:
                #    print((node, desirable_position) in self.G.edges, node, desirable_position, self.G.edges)
                #    print(obs, desirable_position, self.G.edges[node, desirable_position]['counter'])
                self._try_to_move(agent, node, desirable_position)

    def _try_pass_potential(self, node):
        sum_energy = np.sum([agent.energy for agent in self.G.nodes[node]['buffer']])
        # print(sum_energy, G.nodes[node]['potential'], [agent.energy for agent in G.nodes[node]['buffer']])
        if sum_energy > self.G.nodes[node]['potential']:
            sort_energy = sorted(self.G.nodes[node]['buffer'], key=lambda x: x.energy, reverse=True)
            for agent in sort_energy:
                # agent.energy -= 0.1
                self.G.nodes[node]['local'].append(agent)
                self.G.nodes[node]['buffer'].remove(agent)

    def step(self):
        for node in self.G.nodes:
            # Maybe sort with loosing energy to protect long waited agents.
            # Try without sort
            self.G.nodes[node]['local'] = sorted(self.G.nodes[node]['local'], key=lambda x: x.energy, reverse=True)
        self._give_energy()
        for node in self.G.nodes:
            self._agent_step(node)
                    #print(agent, node, desirable_position, G.nodes[node]['local'], G.nodes[desirable_position]['buffer'])
        for node in self.G.nodes:
            self._try_pass_potential(node)
        for e in self.G.edges:
            self.G.edges[e]['counter'] = 0


    def reset(self):
        for node in self.G.nodes:
            self.G.nodes[node]['signal'] = 0
            self.G.nodes[node]['local'] = []
            self.G.nodes[node]['buffer'] = []


class Agent_executor:
    """
    Class that contains agents and environment and make them interact.
    """

    class Statistic(object):
        def __init__(self, env, agents, time_step):
            self.traectory = defaultdict(list)
            self.is_loc_or_buff = defaultdict(list)
            self.energy = defaultdict(list)
            self.node_energy = defaultdict(list)
            self.signal = defaultdict(list)
            self.get_stat(env, agents, time_step)


        def get_stat(self, env, agents, time_step):
            # Agent energy, agent position, node signal
            for agent in agents:
                self.energy[str(agent)].append([agent.energy, time_step])
            for node in G.nodes:
                s_e = 0
                for agent in G.nodes[node]['local']:
                    self.traectory[str(agent)].append([node, time_step])
                    self.is_loc_or_buff[str(agent)].append([1, time_step])
                    s_e += agent.energy
                self.node_energy[node].append([s_e, time_step])
                for agent in G.nodes[node]['buffer']:
                    self.traectory[str(agent)].append([node, time_step])
                    self.is_loc_or_buff[str(agent)].append([0, time_step])
                self.signal[str(node)].append([G.nodes[node]['signal'], time_step])


        def plot_data(self, data):
            # create n figures for each node in graph and make separete plot with label
            figure, axes = plt.subplots(len(data), 1, figsize=(10, 10))
            for k, ax in zip(data, axes):
                x = [i[1] for i in data[k]]
                y = [i[0] for i in data[k]]
                ax.plot(x, y)
                if 'A' not in k:
                    ax.set_title(f'Node {k}')
                else:
                    ax.set_title(f'{k}')
            plt.show()

        def agent_pos_to_graph(self, agent):
            g = nx.DiGraph()
            for i in range(len(self.traectory[agent]) - 1):
                if (self.traectory[agent][i][0], self.traectory[agent][i+1][0]) in g.edges:
                    g.edges[self.traectory[agent][i][0], self.traectory[agent][i+1][0]]['weight'] += 1
                else:
                    g.add_edge(self.traectory[agent][i][0], self.traectory[agent][i+1][0], weight=1)
                g.add_node(self.traectory[agent][i][0], energy=self.energy[agent][i][0], local=self.is_loc_or_buff[agent][i][1])
            i = len(self.traectory[agent]) - 1
            if i >= 0:
                g.add_node(self.traectory[agent][i][0],
                       energy=self.energy[agent][i][0],
                       local=self.is_loc_or_buff[agent][i][1])
            return g

        def plot_agent(self, agents):
            figure, axes = plt.subplots(len(agents), 1, figsize=(10, 10))
            axes = [axes] if not isinstance(axes, np.ndarray) else axes
            for k, ax in zip(agents, axes):
                g = self.agent_pos_to_graph(k)
                e_weights = [g.edges[e]['weight'] for e in g.edges]
                n_energies = [150*g.nodes[n]['energy'] if 'energy' in g.nodes[n] else 0 for n in g.nodes]
                n_color = ['blue' if g.nodes[n]['local'] else 'red' for n in g.nodes]
                pos = nx.spring_layout(g)
                nx.draw_networkx_nodes(g, pos, node_size=n_energies, node_color=n_color, ax=ax)
                nx.draw_networkx_edges(g, pos, width=np.sqrt(e_weights), ax=ax)
                nx.draw_networkx_labels(g, pos, ax=ax)
                ax.set_title(f'Agent {k}')
            plt.show()


    def __init__(self, env, agents, positions=None):
        self.time_step = 0
        self.env = env
        self.G = env.G
        self.agents = agents
        self.positions = positions
        if positions is None:
            self.positions = np.random.choice(list(G.nodes), len(agents))
        self._init_agents_positions()
        self.stats = self.Statistic(env, agents, self.time_step)

    def _init_agents_positions(self):
        for agent, position in zip(self.agents, self.positions):
            self.G.nodes[position]['local'].append(agent)

    def remove_weak_agents(self, scale=1):
        energy_level = scale * np.median([agent.energy for agent in self.agents])
        count = 0

        for node in self.G.nodes:
            agents_in_node = self.G.nodes[node]['local'] + self.G.nodes[node]['buffer']
            for agent in agents_in_node:
                if agent.energy < energy_level or (len(self.agents) > 1 and agent.energy == energy_level):
                    #print('rem', agent, agent.energy, energy_level)
                    if agent in self.G.nodes[node]['local']:
                        self.G.nodes[node]['local'].remove(agent)
                    if agent in self.G.nodes[node]['buffer']:
                        self.G.nodes[node]['buffer'].remove(agent)
                    self.agents.remove(agent)
                    count += 1
        return count

    def add_new_agents(self, n, type):
        for _ in range(n):
            agent = type(0.5)
            self.agents.append(agent)
            position = np.random.choice(list(self.G.nodes))
            self.positions.append(position)
            self.G.nodes[position]['local'].append(agent)
            # self._init_agents_positions()

    def full_energy(self):
        return np.sum([agent.energy for agent in self.agents]), np.sum([self.G.nodes[node]['signal'] for node in self.G.nodes])


    def run(self, n_steps):
        for _ in range(n_steps):
            self.stats.get_stat(self.env, self.agents, self.time_step)
            self.env.step()
            self.time_step += 1
        self.stats.get_stat(self.env, self.agents, self.time_step)
            # self.env.put_input_vector([1, 0, 0], [0, 1, 2])

    # def get_node_hist(self):
    #     return np.array([self.env.G.nodes[i]['history'] for i in self.env.G.nodes])
    #
    # def plot_signals(self, node_signal):
    #     # create n figures for each node in graph and make separete plot with label
    #     figure, axes = plt.subplots(len(self.env.G.nodes), 1, figsize=(10, 10))
    #     for i, ax in enumerate(axes):
    #         ax.plot(node_signal[i, :])
    #         ax.set_title(f'Node {i}')
    #     plt.show()

class Model(object):
    def __init__(self, executor, x_max_shape, y_shape):
        self.executor = executor
        self.y_shape = y_shape
        self.x_max_shape = x_max_shape

    def forward(self, X):
        self.executor.env.put_input_vector(X, np.arange(len(X)))
        self.executor.run(10)
        out_put = np.zeros(self.y_shape)
        self.agents_in_output = defaultdict(list)
        for n in self.executor.G.nodes:
            if self.x_max_shape < n < self.x_max_shape + self.y_shape:
                # energy = [e[0]  for e in self.executor.stats.node_energy[n][self.executor.time_step - 4:-1]]
                # out_put[n - self.x_max_shape] = np.mean(energy)
                energy = [agent.energy for agent in self.executor.G.nodes[n]['local']]
                out_put[n - self.x_max_shape] = len(self.executor.G.nodes[n]['local']) +  np.sum(energy)
                out_put = (out_put+ 0.001) / (np.sum(out_put) + 0.001)
                self.agents_in_output[n].append(self.executor.G.nodes[n]['local'])
        return out_put

    def backward(self, y_pred, y_true):
        for n in self.executor.G.nodes:
            if self.x_max_shape < n < self.x_max_shape + self.y_shape:
                error = 0.5 - (y_true[n - self.x_max_shape] - y_pred[n - self.x_max_shape])**2
                for agent in self.executor.G.nodes[n]['local']:
                    agent.energy += error
        count = self.executor.remove_weak_agents()
        self.executor.add_new_agents(count, MemAgent)






# test if name == main

if __name__ == "__main__":
    np.random.seed(4)
    a = [1,]
    for i in range(20):
        a.append(a[-1]*0.8)
    print(sum(a), a)


    agents = [MemAgent() for _ in range(3)]
    #agents[0] = MemAgent()
    G = create_G(10, w=3)
    print(G.nodes(data=True))
    env = Environment(G)
    a_ex = Agent_executor(env, agents=agents, positions=[0]*len(agents)) #, 0, 0, 1, 1])
    env.put_input_vector([1, 0, 0], [0, 1, 2])
    print(G.nodes[0]['signal'], G.nodes[1]['signal'], G.nodes[2]['signal'], G.nodes[0]['local'])

    model = Model(a_ex, 3, 3)
    back = []
    for i in range(1000):
        pred_y = model.forward([1, 0, 0])
        model.backward(pred_y, [0, 1, 0])
        back.append(np.sum((pred_y - [0, 1, 0])**2))
        #print(i, agents, agents[0].energy, agents[-1].energy)
    print(back)
    plt.plot(back)
    plt.show()



    # a_ex.run(10)
    stat = a_ex.stats
    #stat.plot_data(stat.energy)
    #stat.plot_data(stat.signal)
    #print(stat.traectory['MAg4'])
    print('e', agents[0].energy, agents[0].memory)
    stat.plot_agent(['MAg6'])#, 'MAg1', 'MAg2', 'MAg3', 'MAg4'])

    #env._give_energy()
    #print("agent energy in node s l attr of node:",
    #    agents[2].energy, G.nodes[0]['signal'], G.nodes[0]['local'])
    # for i in range(10):
    #     env.step()
    #     if i % 10 == 0:
    #         env.put_input_vector([1, 0, 0], [0, 1, 2])
    #     if i % 15 == 0:
    #         env.remove_weak_agents()
    #         env.add_new_agents(3, 'mem')
    #         #print(env.full_energy())


