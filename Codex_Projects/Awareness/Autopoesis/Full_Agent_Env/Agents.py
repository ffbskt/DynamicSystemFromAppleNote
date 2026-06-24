import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import re

def softmax(x):
    """Compute softmax values for each set of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def check_pattern(string, column):
    # Compile the regular expression pattern
    pattern = re.compile(f'p_{column}_\d\*')

    # Check if the string matches the pattern
    if pattern.fullmatch(string):
        return True
    else:
        return False



class Qtable:
    def __init__(self, action_space, alpha=0.5, gamma=0.6):
        self.q_table = defaultdict(lambda: np.zeros(action_space))
        self.alpha = alpha
        self.gamma = gamma
        # do we need?? self.episode_ind = 0
        # How we can find
        # ??? self.action_label = {i: -1 for i in range(self.action_space)}
    def update(self, state, action, reward, next_state, done=False):
        old_value = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        if done:
            next_max = 0
        new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
        #print('new_value:', new_value, self.q_table[state][action], reward, next_max, old_value)
        self.q_table[state][action] = new_value

    def __call__(self, state):
        #print('call', state, self.q_table[state], self.q_table.keys())
        action = np.argmax(self.q_table[state])
        score = self.q_table[state][action]
        return action, score

    def print_q_table(self, env=None):
        print("Q-table:", self)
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


class QLearningAgent:
    def __init__(self, action_space, *args, **kwargs):
        #super().__init__(*args, **kwargs)
        self.norm_rand = False
        self.action_space = action_space
        self.epsilon = kwargs['epsilon']
        self.qt = Qtable(action_space, alpha=kwargs['alpha'], gamma=kwargs['gamma'])

    def update(self, state, action, reward, next_state, done=False):
        # super().update(state, action, reward, next_state)
        self.qt.update(state, action, reward, next_state, done)

    def choose_action(self, state, add_score=False):
        if np.random.uniform(0, 1) < self.epsilon:
            if self.norm_rand:
                prob = softmax(self.qt.q_table[state])
                #print('r', prob)
                return np.random.choice(len(prob), p=prob)
            #print('r')
            if add_score:
                return np.random.choice(self.action_space), 5
            return np.random.choice(self.action_space)
        else:
            action, score = self.qt(state)
            if add_score:
                return action, score
            return action

    def print_q_table(self, env=None):
        self.qt.print_q_table(env)




class QNLearningAgent(QLearningAgent):
    try:
        p += 1
    except NameError:
        p = 0
    def __init__(self, action_space, *args, **kwargs):
        super().__init__(action_space, *args, **kwargs)
        self.mem_size = [0, 1, 2, 4] #[1,2,3]
        self.prev_states = []# [[] for _ in self.mem_size]
        self.qt_buccet = [Qtable(action_space, alpha=kwargs['alpha'], gamma=kwargs['gamma']) for _ in self.mem_size]
        self.epsilon = kwargs['epsilon'] / 2

    def last_n(self, memory, n):
        if n == 0:
            return '$'
        else:
            return memory[-n:]

    def update(self, state, action, reward, next_state, done=False):
        for i, mem in enumerate(self.mem_size):
            state_full = self.last_n(self.prev_states, mem)
            next_full = self.last_n(self.prev_states + [next_state], mem)
            state_full = '$'.join(state_full)
            next_full = '$'.join(next_full)
            self.qt = self.qt_buccet[i]
            super().update(state_full, action, reward, next_full, done)
        if done:
            self.prev_states = []

    def choose_action(self, state):
        self.prev_states.append(state)
        actions = []
        for i, mem in enumerate(self.mem_size):
            # print('mem', mem, self.prev_states, self)

            state_full = self.last_n(self.prev_states, mem)
            #print(state_full, self.prev_states)
            state_full = '$'.join(state_full)
            self.qt = self.qt_buccet[i]
            act, score = super().choose_action(state_full, add_score=True)
            actions.append((score, act))
        # ?? Is it situarions where better do not take max score ?? Weighs depend of n/dispersion, score, self.state.
        #print('Q', actions)
        arg_max = np.argmax([score for score, _ in actions])

        if self.p == 0: print('Q', actions, arg_max)
        return sorted(actions, reverse=True)[0][1]

class Q2LearningAgent(QLearningAgent):
    def __init__(self, action_space, *args, **kwargs):
        super().__init__(action_space, *args, **kwargs)
        self.mem_size = kwargs['mem_size'] or 0
        self.prev_states = []

    def last_n(self, memory, n):
        if n == 0:
            return '$'
        else:
            return memory[-n:]

    def update(self, state, action, reward, next_state, done=False):
        state_full = self.last_n(self.prev_states, self.mem_size)
        next_full = self.last_n(self.prev_states + [next_state], self.mem_size)
        state_full = '$'.join(state_full)
        next_full = '$'.join(next_full)
        super().update(state_full, action, reward, next_full, done)
        if done:
            self.prev_states = []

    def choose_action(self, state):
        self.prev_states.append(state)
        state_full = self.last_n(self.prev_states, self.mem_size)
        state_full = '$'.join(state_full)
        return super().choose_action(state_full)


class QAnyLearningAgent(QLearningAgent):
    try:
        p += 1
    except NameError:
        p = 0
    def __init__(self, action_space, *args, **kwargs):
        super().__init__(action_space, *args, **kwargs)
        self.mem_size = [0, 1, 2, 4] #[1,2,3]
        self.prev_states = []# [[] for _ in self.mem_size]
        self.qt_buccet = [Qtable(action_space, alpha=kwargs['alpha'], gamma=kwargs['gamma']) for _ in self.mem_size]
        self.epsilon = kwargs['epsilon'] / 2

    def last_n(self, memory, n):
        if n == 0:
            return '$'
        else:
            return memory[-n:]

    def update(self, state, action, reward, next_state, done=False):
        for i, mem in enumerate(self.mem_size):
            state_full = self.last_n(self.prev_states, mem)
            next_full = self.last_n(self.prev_states + [next_state], mem)
            state_full = '$'.join(state_full)
            next_full = '$'.join(next_full)
            if i == len(self.mem_size) - 1:
                state_full = self.two_state(self.prev_states)
            self.qt = self.qt_buccet[i]
            super().update(state_full, action, reward, next_full, done)
        if done:
            self.prev_states = []

    def two_state(self, state):
        prev_staes_str = '&'.join(self.prev_states)
        if check_pattern(prev_staes_str, 0):
            return 'pizda'
        elif check_pattern(prev_staes_str, 1):
            return 'jopa'
        return 'gavno'



    def choose_action(self, state):
        self.prev_states.append(state)
        actions = []
        for i, mem in enumerate(self.mem_size):
            # print('mem', mem, self.prev_states, self)

            state_full = self.last_n(self.prev_states, mem)
            #print(state_full, self.prev_states)
            state_full = '$'.join(state_full)
            if i == len(self.mem_size) - 1:
                state_full = self.two_state(self.prev_states)
            self.qt = self.qt_buccet[i]
            act, score = super().choose_action(state_full, add_score=True)
            actions.append((score, act))
        # ?? Is it situarions where better do not take max score ?? Weighs depend of n/dispersion, score, self.state.
        #print('Q', actions)
        arg_max = np.argmax([score for score, _ in actions])

        if self.p == 0: print('Q', actions, arg_max)
        return sorted(actions, reverse=True)[0][1]


#______________________Pattern Agent__________________________

if __name__ == '__main__':

    # agent = QLearningAgent(4, alpha=0.1, gamma=0.9, epsilon=0.5)
    # agent.qt.q_table['p_0_0'] = 1
    # agent.qt.q_table['p_0_1'] = 0
    # agent.qt.print_q_table()
    #
    # agent = Q2LearningAgent(4, alpha=0.1, gamma=0.9, epsilon=0.5, mem_size=0)
    # a1 = agent.choose_action('p_0_0')
    # agent.update('p_0_0', 1, 2, 'p_0_1')
    # a2 = agent.choose_action('p_0_1')
    # agent.update('p_0_1', 1, -1, 'c_0', done=True)
    # print(agent.prev_states, a1, a2)
    # #agent.update('p_0_2', 1, 3, 'c_0')
    # agent.qt.print_q_table()

    agent = QAnyLearningAgent(4, alpha=0.1, gamma=0.9, epsilon=0.0, mem_size=1)
    agent.choose_action('s')
    agent.update('s', 1, 1, 'p_0_1')
    agent.choose_action('p_0_1')
    agent.update('p_0_1', 1, 1, 'p_0_2')
    agent.choose_action('p_0_2')
    agent.update('p_0_2', 1, 3, 'c_0')
    #agent.prev_states = ['s', 'p_0_1'] # for Q2 agent
    agent.prev_states = ['p_0_1', 's', 'p_0_1'] # for QN agent
    print(agent.choose_action('p_0_2'))
    agent.qt_buccet[0].print_q_table()
    agent.qt_buccet[-1].print_q_table()
    print(agent.p)

