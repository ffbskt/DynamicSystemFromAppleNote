"""
Process of create from seq higher hirarchy seq.

"""


import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
from SimplifyStructure import SimpleTransferAgent

class Obs_pat:
    def __init__(self):
        self.last_input_indx = 0

    def step(self):
        self.last_input_indx += 1

    def get_obs(self):
        #print(self.last_input_indx)
        if self.last_input_indx % 7 == 0:
            return 1
        if self.last_input_indx % 8 == 0:
            return 1
        return self.last_input_indx % 3 + 1 #self.seq[self.last_input_indx]

    def reset(self):
        self.last_input_indx = 0

op = Obs_pat()
col = []
for i in range(100):
    col.append(op.get_obs())
    op.step()

#plt.plot(col)
#plt.show()



def reward_step(agent, obs_pat, score):
    obs = obs_pat.get_obs()
    if agent.out == obs_pat.get_obs():
        score.append((1, obs))
    elif agent.out == 0:
        score.append((0, obs))
    else:
        score.append((-1, obs))

n =20

def agent_process(agent, obs_pat, n=10):
    obs_pat.reset()
    score = []
    for i in range(n):
        agent.step(obs_pat.get_obs())
        obs_pat.step()
        reward_step(agent, obs_pat, score)


    return score

np.random.seed(0)
sa = SimpleTransferAgent('sa', 4)
sa2 = SimpleTransferAgent('sa2', 4)
sa3 = SimpleTransferAgent('sa3', 4)

sc1 = agent_process(sa, op, n)
sc2 = agent_process(sa2, op,n)
sc3 = agent_process(sa3, op,n)

def agent_full_score(agent_list, score_list):
    score_sum = {}
    for i, agent in enumerate(agent_list):
        score_sum[agent.name] = np.sum([i[0] for i in score_list[i]])
    return score_sum


def mean_score_by_observation(data):
    # Create a dictionary to hold the sum of scores and the count of occurrences for each observation
    score_sums = defaultdict(int)
    count = defaultdict(int)

    # Sum scores and count occurrences for each observation
    for score, observation in data:
        score_sums[observation] += score
        count[observation] += 1

    # Calculate the mean score for each observation
    mean_scores = {obs: score_sums[obs] / count[obs] for obs in score_sums}

    return mean_scores

def agent_obs_score(agent_list, score_list):
    obs_score = {}
    for i, agent in enumerate(agent_list):
        obs_score[agent.name] = mean_score_by_observation(score_list[i])
    return obs_score


print(agent_full_score([sa, sa2, sa3], [sc1, sc2, sc3]))
obs_score = (agent_obs_score([sa, sa2, sa3], [sc1, sc2, sc3]))
print(obs_score)

print('--score 1', sc1)
print(sc2)

# _____Create composition of agents_____

def transform_data(data):
    transformed = {}
    for agent, observations in data.items():
        for observation, score in observations.items():
            if observation not in transformed:
                transformed[observation] = {}
            transformed[observation][agent] = score
    return transformed

obs2agent = transform_data(obs_score)
print(obs2agent)

def compose_agents(agents, obs2agent, obs_pat, n=10):
    # add to each observation best agent
    seq = []
    for i in range(n):
        obs = obs_pat.get_obs()
        agent = max(obs2agent[obs], key=obs2agent[obs].get)
        seq.append((obs, agent))
        obs_pat.step()
    return seq

seq = compose_agents([sa, sa2, sa3], obs2agent, op,n)
print(seq)

# _____Create composition of agents 2_____
def compose2(agents, scores, obs_pat, n=10):
    # add to each observation best agent
    obs_pat.reset()
    seq = []
    for i in range(n):
        obs_pat.step() # predict next observation
        obs = obs_pat.get_obs()
        best_agent = agents[np.argmax([sc[i][0] for sc in scores])]
        assert obs == [sc[i] for sc in scores][0][1], "observation does not match score"
        #assert best_agent[1] == obs, "best agent does not match observation"
        seq.append(best_agent.name)

    return seq

print(compose2([sa, sa2, sa3], [sc1, sc2, sc3], op, n))

# Need a loop agent
# need rethinking of composite process




# plt.plot([i[0] for i in sc1])
# plt.plot([i[0] for i in sc2])
# plt.plot([i[0] for i in sc3])
# plt.legend(['sa', 'sa2', 'sa3'])
# plt.show()