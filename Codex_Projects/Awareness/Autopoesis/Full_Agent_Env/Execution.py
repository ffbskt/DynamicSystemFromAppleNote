import numpy as np
from Patterns2 import find_real_best_pattern, apply_pattern


def add_pattern(env, patterns=[]):
    if patterns:
        for pattern in patterns:
            # print(pattern)
            apply_pattern(env, pattern[0])

def train(agent, env, episodes=10000, patterns=[]):
    episode_list = []
    reward_list = []
    # Training loop
    r = 0
    for i in range(episodes):#1000000):
        #print('qq', env.reset())
        state = env.reset()
        add_pattern(env, patterns)
        done = False
        e = 0

        while not done:
            action = agent.choose_action(state)
            #action = action[0]
            next_state, reward, done, info = env.step(action)
            #if isinstance(agent, QLearningAgent):
            #    print('eeee', reward, action, state, agent.qt.q_table[state], i)
            #print(state, action, reward, next_state)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            e += 1
            r += reward
        episode_list.append(e)
        t = int(np.sqrt(episodes))
        if i % t == 0:
            #print(f'Episode {i}, reward: {np.mean(reward_list[-30:])}, steps: {e}, epsilon: {agent.epsilon}')
            #print(agent.q_table['p_0_0'])
            if agent.epsilon > 0.1:
                agent.epsilon *= 0.95
            reward_list.append(r/t)
            r = 0

    return episode_list, reward_list, agent

def test_agent(agent, env, episodes=10, load=False, patterns=[]):
    reward_list = []
    agent.epsilon = 0
    for i in range(episodes):
        obs = env.reset()
        #if 'prev_states' in dir(agent):
        #    agent.prev_states = []
        add_pattern(env, patterns)
        done = False
        if load:
            print('_________new_game_________', env.reward_node, env.G.nodes(data=True))
        r = 0
        while not done:
            action = agent.choose_action(obs)
            obs, reward, done, info = env.step(action)
            if load:
                print(agent.qt.q_table, obs, agent.choose_action(obs), agent.prev_states)
                print(f"action: {action}, reward: {reward}, obs: {obs}")
            r = int(reward == 5)
        reward_list.append(r)
    if load:
        print(f"Test average reward: {np.mean(reward_list)}")
    return reward_list


def train_multiple_agents(agents_table, env, episodes=200, patterns=[]):
    for agent_dat in agents_table:
        agent = agent_dat['agent']
        episode_list, reward_list, train_agent = train(agent, env, episodes=episodes, patterns=patterns)
        agent_dat['agent'] = train_agent
        agent_dat['episode_list'] = episode_list
        agent_dat['reward_list'] = reward_list

def eval_agents(agents_table, env_train, env_test=None, episodes=10, patterns=[]):
    if env_test is None:
        env_test = env_train
    rew_val = []
    for agent_dat in agents_table:
        agent = agent_dat['agent']
        #episode_list, reward_list, train_agent = train(agent, env_train, episodes=episodes)
        #print('train results last 3', np.mean(reward_list[-3:]))
        agent.epsilon = 0
        reward_list = test_agent(agent, env_test, episodes=episodes, patterns=patterns)
        rew_val.append(np.mean(reward_list))
    return rew_val

def create_n_agents(agent_class, action_space=6, n=10, **kwargs):
    agents_table = []
    for i in range(n):
        agents_table.append({'agent': agent_class(action_space, alpha=0.5, gamma=0.9, epsilon=0.5, **kwargs),
                             'episode_list': None,
                             'norm_rand': True,
                            'reward_list': None})
        # TODO agent_class(**kwards) instead
    return agents_table
