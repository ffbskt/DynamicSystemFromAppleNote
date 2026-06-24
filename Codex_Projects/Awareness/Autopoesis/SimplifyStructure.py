import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random

seq = [1,2,3,2,1,2,3,2,1,2,3,2,1,2,3,2,1] * 50

class Obs_pat:
    def __init__(self, seq):
        self.seq = seq
        self.last_input_indx = 0

    def step(self):
        self.last_input_indx += 1

    def get_obs(self):
        return self.last_input_indx % 3 + 1 #self.seq[self.last_input_indx]

    def reset(self):
        self.last_input_indx = 0

obs_pat = Obs_pat(seq)

class Agent:
    def __init__(self, name, out=None):
        self.name = name
        self.out = out

    def step(self, x):
        pass

    def reset(self, score=None):
        pass

class RAgent(Agent):
    #
    def step(self, obs):
        self.out = np.random.randint(0, 5)


class SimpleTransferAgent(Agent):
    """
    More degree of freedom. Make posible to compose and even score better than smart agent.
    """

    def __init__(self, name, size=5, out=None):
        super().__init__(name)
        self.size = size
        self.reset()

    def step(self, obs):
        self.out = self.transfer_matrix[obs]

    def reset(self, score=None):
        self.transfer_matrix = np.random.randint(0, 5, size=(self.size))

sa = SimpleTransferAgent('sa', 3)
sa.step(2)



class CompositeAgent(Agent):
    def __init__(self, name, score, n_agents=10, out=None):
        super().__init__(name)
        #self.name = name
        #self.out = out if out else 0
        self.score = score  # observation of own reward
        self.n_agents = n_agents
        self.reset(score)

    def reset(self, score=None):
        self.memory = defaultdict(lambda: None)  # memory with observation as key and SimpleTransferAgent as value
        self.agents = [SimpleTransferAgent(f"a_{i}") for i in range(self.n_agents)]  # generate 10 agents
        self.last_rew = 0
        self.last_agent = None
        self.last_obs = 0
        self.last_out = None # for debug only
        self.score = score

        # Add generated agents to memory
        for obs in range(5):  # Assuming observations are integers from 0 to 4
            self.memory[obs] = random.choice(self.agents)
        self.last_agent = self.memory[np.random.choice(list(self.memory.keys()))]  # Choose a random agent from memory

    def step(self, obs):
        # Use the agent from memory to get the action
        self.cur_agent = self.memory[obs]
        self.cur_agent.step(obs)
        self.out = self.cur_agent.out

        # Count last reward and Update the last agent
        r = self.score[self.name] - self.last_rew

        # Update memory based on the reward
        if r > 0:
            self.memory[self.last_obs] = self.last_agent
        else:
            # Remove the last agent from memory if the reward was not positive
            #print('del', self.last_obs, self.last_agent.name, self.memory.keys())
            del self.memory[self.last_obs]
            # Choose a new agent from the remaining agents
            new_agent = random.choice(self.agents)
            self.memory[self.last_obs] = new_agent

        # Update the last observation and reward
        # print(self.last_rew, self.score[self.name],
        #       'obs/out/rew', self.last_obs,
        # self.last_out, r, self.last_agent.name, [a.name for a in self.memory.values()])

        self.last_rew = self.score[self.name]
        self.last_obs = obs
        self.last_out = self.out
        self.last_agent = self.cur_agent

class TaipAgent(Agent):
    def __init__(self, name, score, n_agents=10, out=None):
        super().__init__(name)
        #self.name = name
        #self.out = out if out else 0
        self.score = score  # observation of own reward
        self.n_agents = n_agents
        self.reset(score)
        self.i_obs = () # (r > 0, n_turns)
        self.taip = {}

    def reset(self, score=None):
        self.memory = defaultdict(lambda: None)  # memory with observation as key and SimpleTransferAgent as value
        self.agents = [SimpleTransferAgent(f"a_{i}") for i in range(self.n_agents)]  # generate 10 agents
        self.last_rew = 0
        self.last_agent = None
        self.last_obs = 0
        self.last_out = None # for debug only
        self.score = score

        # Add generated agents to memory
        for obs in range(5):  # Assuming observations are integers from 0 to 4
            self.memory[obs] = random.choice(self.agents)
        self.last_agent = self.memory[np.random.choice(list(self.memory.keys()))]  # Choose a random agent from memory

    def step(self, obs):
        # Use the agent from memory to get the action
        self.cur_agent = self.memory[obs]
        self.cur_agent.step(obs)
        self.out = self.cur_agent.out

        # Count last reward and Update the last agent
        r = self.score[self.name] - self.last_rew

        # Update memory based on the reward
        if r > 0:
            self.memory[self.last_obs] = self.last_agent
        else:
            # Remove the last agent from memory if the reward was not positive
            #print('del', self.last_obs, self.last_agent.name, self.memory.keys())
            del self.memory[self.last_obs]
            # Choose a new agent from the remaining agents
            new_agent = random.choice(self.agents)
            self.memory[self.last_obs] = new_agent

        # Update the last observation and reward
        # print(self.last_rew, self.score[self.name],
        #       'obs/out/rew', self.last_obs,
        # self.last_out, r, self.last_agent.name, [a.name for a in self.memory.values()])

        self.last_rew = self.score[self.name]
        self.last_obs = obs
        self.last_out = self.out
        self.last_agent = self.cur_agent



class CleverAgent:
    def __init__(self, name, out, score):
        self.name = name
        self.out = out
        self.score = score # observation of own reward
        self.reset(score)

    def reset(self, score=None):
        self.memory = defaultdict(lambda : defaultdict(int))
        self.last_obs = None
        self.last_rew = 0
        self.score = score

    def step(self, obs):
        r = self.score[self.name] - self.last_rew
        self.memory[self.last_obs][self.out] += r
        if obs in self.memory and np.random.rand() < 0.8:   # block of policy. Choose best or random unknown action
            self.out = max(self.memory[obs], key=self.memory[obs].get)
        else:
            self.out = np.random.randint(0, 5)
        self.last_obs = obs
        self.last_rew = self.score[self.name]

        #print('______', r, self.score[self.name], self.last_rew, (self.memory.get(2)), self.score)





def reward_step(agent_col, score, obs_pat=obs_pat):

    for agent in agent_col:
        if agent.out == obs_pat.get_obs():
            score[agent.name] += 1
        elif agent.out== 0:
            score[agent.name] -= 0.5
        else:
            score[agent.name] -= 1



def return_agent_collection(agent=Agent, n_agents=10, start_indx=0):
    agent_collection = []
    for i in range(start_indx, start_indx + n_agents):
        agent_collection.append(agent(name=i, out=np.random.randint(0, 5)))
    return agent_collection


def run_simulation(n_restarts=10, n_steps=100, agent_collection=None, obs_pat=obs_pat):
    stats = defaultdict(lambda : defaultdict(list))
    for i in range(n_restarts):
        #score_box = []
        score = defaultdict(int)
        obs_pat.reset()
        for agent in agent_collection:
            agent.reset(score)
        for i in range(n_steps):
            for agent in agent_collection:
                agent.step(obs_pat.get_obs())
                print(agent.name, obs_pat.get_obs(), agent.out)
            obs_pat.step()
            reward_step(agent_collection, score, obs_pat=obs_pat)
            #print(obs_pat.get_obs(), score)
            for agnnt in score:
                stats[agnnt][i].append(score[agnnt])

    # mean stats and variance stats
    mean_stats = defaultdict(list)
    variance_stats = defaultdict(list)
    for agnnt in stats:
        for i in stats[agnnt]:
            mean_stats[agnnt].append(np.mean(stats[agnnt][i]))
            variance_stats[agnnt].append(np.var(stats[agnnt][i]))



    return mean_stats, variance_stats



# print(cla.memory)
# for agent in agent_collection:
#     print(agent.name, agent.out)



def plot_agent_scores(agent_mean_scores, agent_variance_scores=None):
    # Initialize a dictionary to store scores for each agent


    # Create a list of time steps
    a = list(agent_mean_scores.keys())[0]
    time_steps = list(range(len(agent_mean_scores[a])))

    # Plot the scores for each agent
    for agent, scores in agent_mean_scores.items():
        line, = plt.plot(time_steps, scores, label=str(agent))

        # Add label to the line
        plt.annotate(str(agent),
                     xy=(time_steps[-1], scores[-1]),
                     xytext=(5, 0),
                     textcoords='offset points',
                     color=line.get_color(),
                     va='center')

        if agent_variance_scores and agent in agent_variance_scores:
            std_dev = np.sqrt(agent_variance_scores[agent])
            plt.fill_between(time_steps, scores - std_dev, scores + std_dev, alpha=0.2)

    # Add labels and title
    plt.xlabel('Time Step')
    plt.ylabel('Score')
    plt.title('Agent Scores Over Time')

    # Display the plot
    plt.show()





import unittest

class TestCompositeAgent(unittest.TestCase):
    def setUp(self):
        self.score = {'CompositeAgent': 0, 'ideal': 0}
        self.agent = CompositeAgent('CompositeAgent', score=self.score, n_agents=100)
        self.ideal_trans_agent = SimpleTransferAgent('ideal', 2)
        self.ideal_trans_agent.transfer_matrix = np.array([0, 1, 2, 3, 4, 5])
        self.agent.memory[2] = self.ideal_trans_agent

    def test_step(self):


        def reward(obs, agent, score):
            if agent.out == obs:
                if agent.name == "CompositeAgent":
                    print(agent.cur_agent.name)
                score[agent.name] += 1
            elif agent.out == 0:
                score[agent.name] -= 0.5
            else:
                score[agent.name] -= 1


        for i in range(8):
            obs = i % 3 + 1
            self.agent.step(obs)
            self.ideal_trans_agent.step(obs)
            reward(obs, self.agent, self.score)
            reward(obs, self.ideal_trans_agent, self.score)
            print(self.score, obs, self.agent.out, self.agent.last_rew, self.agent.last_agent.name, self.agent.memory.keys())
        print(self.score)


if __name__ == '__main__':
    agent_collection = return_agent_collection(Agent, 3)
    agent_collection.extend(return_agent_collection(SimpleTransferAgent, 3, 5))
    rand_agent = RAgent('ragent', 3)
    agent_collection.append(rand_agent)
    score = defaultdict(int)
    cla = CleverAgent('clever', 3, score=score)
    agent_collection.append(cla)
    composite_agent = CompositeAgent('CompositeAgent', score=score, n_agents=100)
    agent_collection.append(composite_agent)

    mean_stats, variance_stats = run_simulation(n_restarts=10, n_steps=30, agent_collection=agent_collection,
                                                obs_pat=obs_pat)
    variance_stats = {agent: variance_stats[agent] for agent in ['CompositeAgent', 'clever']}
    plot_agent_scores(mean_stats, variance_stats)

    unittest.main()
