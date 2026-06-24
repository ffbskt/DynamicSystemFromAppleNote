import random
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from Graph.GraphTransformation import NodeCollection

class Agent:
    next_id = 1  # Class variable to keep track of the next ID to assign

    def __init__(self, node_collection=None):
        self.id = Agent.next_id
        Agent.next_id += 1
        # self.score = 0 No self score - only observation and memory of score if it has memory. Score is external.
        self.output = []
        self.nc = node_collection if node_collection else NodeCollection()
        self.g = self.__init_memory__()



    def __init_memory__(self):
        self.g = nx.DiGraph()
        for node_name in ['input_memory', 'input_outer_reward', 'input_seq',
                          'output', 'internal_memory', 'patterns']:
            indx = self.nc.add_new_node({'sign': node_name, 'type':'base'})
            self.g.add_node(indx, sigb=node_name, type='base')
        self.g.add_edge(self.nc.sign2nodes['input_memory'][0], self.nc.sign2nodes['input_outer_reward'][0])
        self.g.add_edge(self.nc.sign2nodes['input_memory'][0], self.nc.sign2nodes['input_seq'][0])

        return self.g


    def step(self, x):
        self.__remember_seq(x, self.nc.sign2nodes['input_seq'][0])
        self.desision()
        self.__get_output()
        self.output = self.output[-1]


    #def remember_state(self, x):
    #    self.memory['input'] += str(x)
    #    self.memory['output'] += str(self.output)
    #    self.memory['score'].append(np.round(self.score, 2))
    #    self.memory['mem_ptr'] += str(self.memory_patterns)

    def __remember_seq(self, seq, start_node=5):
        previous_node = start_node  # Start with node 5
        if isinstance(seq, int):
            seq = [seq,]
        for x in seq:  # Create nodes based on the length of x
            indx = self.nc.add_new_node({'sign': x, 'type':'input'})
            self.g.add_node(indx, sign=x, type='input')  # Add node to the graph
            self.g.add_edge(previous_node, indx)  # Connect the new node to the previous node
            previous_node = indx  # Update the previous node to the current node

    def desision(self):
        node4 = np.random.randint(0, 5) # Stupid Pattern
        output_node = self.nc.sign2nodes['output'][0]
        # if output_node have children remove it.
        if list(self.g.successors(output_node)):
            self.g.remove_node(list(self.g.successors(output_node))[0])
        # if output_node have no children add a new node.

        indx = self.nc.add_new_node({'sign': node4, 'type':'output'})
        self.g.add_node(indx, sign=node4, type='output')
        self.g.add_edge(output_node, indx)

    def __get_output(self):
        self.output = []
        start_node = self.nc.sign2nodes['output'][0]
        while list(self.g.successors(start_node)):
            start_node = list(self.g.successors(start_node))[0]
            #print(self.nc.nodes_collection, start_node)
            self.output.append(self.nc[start_node]['sign'])



    def init_memory_patterns(self):
        pass



a = Agent()
a.step('abs')
print(a.output)
nx.draw(a.g, with_labels=True)
plt.show()
ll



def evaluate(agent):
    x = [1, 2, 3, 4, 3, 2, 1] * 3
    # Simple evaluation function: score is a random number
    for i in x:
        agent.step(i)
        if i == 4 and agent.output == 4: # banana and mouse open
            agent.score += 1
        elif agent.output != 0:         # not banana mouse closed
            agent.score -= 0.1

def generate_agents(n, mem_pat2=False):
    return [Agent(mem_pat2) for _ in range(n)]

def evaluate_agents(agents):
    for agent in agents:
        evaluate(agent)

def replace_worst_agents(agents, n):
    agents.sort(key=lambda x: x.score)  # Sort agents by score
    agents[:n] = generate_agents(n)  # Replace the worst n agents with new ones
    return agents

# Generate a set of 10 agents
agents = generate_agents(10, False)



# Evaluate them
agent_score = defaultdict(list)
for epoch in range(10):
    evaluate_agents(agents)
    for agent in agents:
        agent_score[agent.id].append(agent.score)

def plot_agent_score(agent_score):
    for agent, score in agent_score.items():
        #if score[-1] > -10:
        plt.plot(score, label=agent)
    plt.legend()
    plt.show()

# Replace the worst 3 agents
#agents = replace_worst_agents(agents, 3)

# Print the IDs and scores of the remaining agents
for agent in agents:
    print(f"Agent ID: {agent.id}, Score: {agent.score}")#, {agent.memory}")

plot_agent_score(agent_score)




"""
self.g = self.__init_memory__()

def __init_memory__(self):
    self.g = nx.DiGraph()
    self.g.add_node(0, name='input_memory', type='base')
    self.g.add_node(1, name='output', type='base')
    self.g.add_node(2, name='internal_memory', type='base')
    self.g.add_node(3, name='patterns', type='base')
"""


