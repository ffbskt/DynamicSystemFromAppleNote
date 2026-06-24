import gymnasium
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
#import gym
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


class QLearningAgent:
    def __init__(self, action_space, alpha=0.1, gamma=0.6, epsilon=0.1):
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = defaultdict(lambda: np.zeros(self.action_space))
        self.action_label = {i: -1 for i in range(self.action_space)}

    def choose_action(self, state):
        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.choice(self.action_space)
        else:
            return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state):
        old_value = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        self.q_table[state][action] = new_value
        self.action_label[action] = next_state

    def print_q_table(self, env=None):

        for k, v in self.q_table.items():
            # v round to 2 decimal places
            ans = []
            if env is not None:
                ak = k
                if '*' in k:
                    ak = k[:-1]
                possible_moves = [ak] + sorted(env.G.neighbors(ak))
                arr = [(v, next_state) for v, next_state in zip(np.round(v, 2), possible_moves)]
                print(f'Possible moves {k}: {arr}')
            else:
                print(f'{k}: {np.round(v, 2)}')

    def show_q_table(self):
        matrix = np.zeros((len(self.q_table), self.action_space))
        for i, k in enumerate(self.q_table):
            matrix[i] = self.q_table[k]
            row_sums = matrix.sum(axis=1)
            #row_sums = matrix.max(axis=1)
            sorted_indices = np.argsort(row_sums)
            sorted_matrix = matrix[sorted_indices]
        plt.figure(figsize=(10, 6))  # Adjust figure size as needed
        plt.imshow(sorted_matrix, aspect='auto', cmap='viridis')
        y_labels = np.array(list(self.q_table.keys()))[sorted_indices]#.reshape(1,-1)
        print(y_labels, sorted_indices)
        print(y_labels[sorted_indices])
        plt.yticks(ticks=np.arange(len(y_labels)), labels=y_labels)
        plt.xticks(ticks=np.arange(self.action_space), labels=[self.action_label[i] for i in range(self.action_space)])
        plt.xlabel('Action (but only for last step, because each state have different actions list)')
        #plt.imshow(sorted_matrix, cmap='hot', interpolation='nearest')
        plt.show()


class MCTS_agent:
    class Node:
        def __init__(self, state, parent=None, action=None):
            self.state = state
            self.parent = parent
            self.children = []
            self.visits = 0
            self.value = 0
            self.action = action  # Action taken to reach this node

        def add_child(self, child_state, action):
            child = Node(child_state, self, action)
            self.children.append(child)
            return child

        def update(self, reward):
            self.visits += 1
            self.value += reward

        def is_fully_expanded(self, action_space):
            return len(self.children) == action_space

    def __init__(self, env, gamma=0.99, simulations=100):
        self.env = env
        self.gamma = gamma
        self.simulations = simulations
        self.root = Node(env.reset())

    def choose_action(self):
        for _ in range(self.simulations):
            node = self.tree_search(self.root)
            reward = self.simulate(node)
            self.backpropagate(node, reward)

        return self.best_action(self.root).action

    def tree_search(self, node):
        while node.is_fully_expanded(self.env.action_space.n):
            node = self.best_child(node)
        return self.expand(node) if not node.is_fully_expanded(self.env.action_space.n) else node

    def expand(self, node):
        tried_actions = [child.action for child in node.children]
        action = np.random.choice([a for a in range(self.env.action_space.n) if a not in tried_actions])
        next_state, _, _, _ = self.env.step(action)
        return node.add_child(next_state, action)

    # def simulate(self, node):
    #     done = False
    #     total_reward = 0
    #     current_state = node.state
    #     steps = 0
    #
    #     while not done and steps < 100:  # Limit the number of steps to prevent infinite loops
    #         action = self.env.action_space.sample()
    #         next_state, reward, done, _ = self.env.step(action)
    #         total_reward += (self.gamma ** steps) * reward
    #         current_state = next_state
    #         steps += 1
    #
    #     return total_reward
    def update(self, state, action, reward, next_state):
        pass

    def backpropagate(self, node, reward):
        while node is not None:
            node.update(reward)
            node = node.parent
            reward = self.gamma * reward  # Discount reward for parent nodes

    def best_child(self, node):
        choices_weights = [(child.value / child.visits) + np.sqrt((2 * np.log(node.visits) / child.visits)) for child in
                           node.children]
        return node.children[np.argmax(choices_weights)]

    def best_action(self, node):
        return self.best_child(node)

if __name__ == "__main__":
    # Create the Taxi-v3 environment
    env = gymnasium.make('Taxi-v3')
    # Initialize the Taxi-v3 environment#
    #env = gym.make('Taxi-v3')

    # Initialize Q-learning agent
    agent = QLearningAgent(env.action_space.n)
    #agent = MCTS_agent(env=env)


    total_epochs, total_penalties = 0, 0
    episodes = 100
    reward_list = []
    # Training loop
    for i in range(10):
        state, _ = env.reset()
        done = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, info, _ = env.step(action)
            agent.update(state, action, reward, next_state)
            state = next_state
            reward_list.append(reward)

        total_epochs += i
        #total_penalties += penalties

    # After training, you can evaluate the agent's performance
    print("Training finished.\n")

    print(f"Results after {episodes} episodes:")
    print(f"Average timesteps per episode: {total_epochs / episodes}")
    #print(f"Average penalties per episode: {total_penalties / episodes}")
    print(f"Average reward per episode: {np.mean(reward_list[-600:])}")
    agent.print_q_table()
    #agent.show_q_table()




    #-----------------------------DQN--------------------------------------------------------------
    # Vectorize the environment
    # env = DummyVecEnv([lambda: env])
    #
    # # Define the agent
    # model = DQN('MlpPolicy', env, verbose=0)
    # #print(env.reset())
    # # Train the agent
    # model.learn(total_timesteps=40000)
    #
    # # Test the trained agent
    # obs = env.reset()
    # for _ in range(200):
    #     action, _states = model.predict(obs, deterministic=True)
    #     obs, reward, done, info = env.step(action)
    #     print(reward)
    #     if done:
    #       obs = env.reset()

    """
    @article{stable-baselines3,
      author  = {Antonin Raffin and Ashley Hill and Adam Gleave and Anssi Kanervisto and Maximilian Ernestus and Noah Dormann},
      title   = {Stable-Baselines3: Reliable Reinforcement Learning Implementations},
      journal = {Journal of Machine Learning Research},
      year    = {2021},
      volume  = {22},
      number  = {268},
      pages   = {1-8},
      url     = {http://jmlr.org/papers/v22/20-1364.html}
    }
    """