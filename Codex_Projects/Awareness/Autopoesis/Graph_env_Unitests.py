from Graph_env import create_G, Agent, MemAgent, Environment, Agent_executor
import unittest
from collections import defaultdict
from unittest.mock import MagicMock


class TestMemAgent(unittest.TestCase):
    def test_initialization(self):
        agent = MemAgent(exploration=0.2)
        self.assertEqual(agent.exploration, 0.2)
        self.assertIsInstance(agent.memory, defaultdict)

    def test_move_with_exploration(self):
        agent = MemAgent(exploration=1)  # Force exploration
        obs = [0, 1, 2, 0]  # Last element is the current node
        action = agent.move(obs)
        self.assertIn(action, obs[:-1])  # Action should be in observed nodes except the last one

    def test_move_with_memory(self):
        agent = MemAgent(exploration=0)  # Prevent exploration
        obs = [0, 1, 2, 1]  # Last element is the current node
        agent.memory[1][2] = 1  # Pretend agent has visited node 2 from node 1
        action = agent.move(obs)
        self.assertEqual(action, 2)  # Expect agent to move to node 2 due to memory

class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.G = create_G(4)  # Assuming create_G is a function that creates a graph with 4 nodes
        self.env = Environment(self.G)

    def test_put_input_vector(self):
        self.env.put_input_vector([1, 0, 0], [0, 1, 2])
        self.assertEqual(self.G.nodes[0]['signal'], 1)
        self.assertEqual(self.G.nodes[1]['signal'], 0)
        self.assertEqual(self.G.nodes[2]['signal'], 0)

    def test_give_energy(self):
        self.env.put_input_vector([1, 0, 0], [0, 1, 2])
        agent = MemAgent()
        self.G.nodes[0]['local'].append(agent)
        self.env._give_energy()
        self.assertGreater(agent.energy, 0)  # Agent should have received energy

    def test_try_to_move(self):
        agent = MemAgent()
        self.G.nodes[0]['local'].append(agent)
        self.G.edges[(0, 1)]['weight'] = 1
        self.env._try_to_move(agent, 0, 1)
        self.assertIn(agent, self.G.nodes[1]['buffer'])  # Agent should be in the buffer of node 1

    def test_agent_step(self):
        agent = MemAgent(exploration=0)  # Force exploration
        self.G.nodes[0]['local'].append(agent)
        self.env.reset()
        self.env._agent_step(0)
        self.assertNotIn(agent, self.G.nodes[0]['local'])  # Agent should have moved from node 0

    def test_try_pass_potential(self):
        agent = MemAgent()
        agent.energy = 1
        self.G.nodes[0]['buffer'].append(agent)
        self.G.nodes[0]['potential'] = 0.9
        self.env._try_pass_potential(0)
        self.assertIn(agent, self.G.nodes[0]['local'])  # Agent should have passed to local

    def test_step(self):
        agent = MemAgent(exploration=0)  # Force exploration
        agent.memory[0][1] = 1
        self.G.nodes[0]['local'].append(agent)
        self.env.put_input_vector([1, 0, 0], [0, 1, 2])
        self.env.step()
        self.assertNotIn(agent, self.G.nodes[0]['local'])  # Agent should have moved from node 0

    def test_reset(self):
        agent = MemAgent()
        self.G.nodes[0]['local'].append(agent)
        self.G.nodes[0]['signal'] = 1
        self.env.reset()
        self.assertEqual(self.G.nodes[0]['signal'], 0)  # Signal should be reset to 0
        self.assertNotIn(agent, self.G.nodes[0]['local'])  # Agent should be removed from node 0





class TestAgentExecutor(unittest.TestCase):
    def setUp(self):
        # Create a mock environment and its graph
        self.G = create_G(4)
        self.env = Environment(self.G)

        # Create agents and their positions
        self.agents = [Agent() for i in range(3)]
        self.positions = [0, 1, 2]

        # Instantiate the Agent_executor
        self.executor = Agent_executor(self.env, self.agents, self.positions)

    def test_init_agents_positions(self):
        self.executor._init_agents_positions()
        for position, agent in zip(self.positions, self.agents):
            self.assertIn(agent, self.G.nodes[position]['local'])

    def test_remove_weak_agents(self):
        # Set up agents with varying energy levels
        for i, agent in enumerate(self.agents):
            agent.energy = i  # 0, 1, 2 energy levels
        ag0 = self.agents[0]
        # Execute the method to remove weak agents
        self.executor.remove_weak_agents()
        # The agent with 0 energy should be removed
        self.assertNotIn(ag0, self.executor.agents)

    def test_add_new_agents(self):
        initial_agent_count = len(self.executor.agents)
        self.executor.add_new_agents(2, 'mem')
        self.assertEqual(len(self.executor.agents), initial_agent_count + 2)
        self.assertIsInstance(self.executor.agents[-1], MemAgent)

    def test_full_energy(self):
        # Set up agents with a specific energy level
        for agent in self.agents:
            agent.energy = 10

        # Set the sum of signals in the environment
        for node in self.G.nodes:
            self.G.nodes[node]['signal'] = 5

        total_energy, total_signal = self.executor.full_energy()
        self.assertEqual(total_energy, 30)  # 3 agents with 10 energy each
        self.assertEqual(total_signal, 20)  # 4 nodes with 5 signal each

    def test_run(self):
        n_steps = 5
        original_step_method = self.env.step
        self.env.step = unittest.mock.Mock(side_effect=original_step_method)
        self.executor.run(n_steps)
        self.assertEqual(self.env.step.call_count, n_steps)
        self.env.step = original_step_method

    # The plot_signals method is not tested here as it involves plotting which is not critical to logic testing


if __name__ == '__main__':
    unittest.main()


"""
# ____ env test ____
G = create_G(4)

env = Environment(G)
agents = [MemAgent(exploration=0)]
agents[0].memory[0][1] = 1
agents[0].memory[1][0] = 1
env.put_input_vector([1, 0, 0], [0, 1, 2])
env.G.nodes[0]['local'].append(agents[0])
env.G.nodes[0]['local'].append(deepcopy(agents[0]))
print("node, signal, local, buffer:")
print([(i, G.nodes[i]['signal'], G.nodes[i]['local'], G.nodes[i]['buffer']) for i in G.nodes])
print(G.edges[0, 1])
env._give_energy()
print([(i, G.nodes[i]['signal'], G.nodes[i]['local'], G.nodes[i]['buffer']) for i in G.nodes])
env.step()
print(G.edges[0, 1])
print([(i, G.nodes[i]['signal'], G.nodes[i]['local'], G.nodes[i]['buffer']) for i in G.nodes])
env.step()
print([(i, G.nodes[i]['signal'], G.nodes[i]['local'], G.nodes[i]['buffer']) for i in G.nodes])
print(agents[0].memory, agents[0].energy)


"""