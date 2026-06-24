# Expirement 4
# Update Agent and Environment classes
# Wisdom is change p0->cls to p0->p1->cls against potential.
# If need MNIST see F.py
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from Agents import QLearningAgent
from Environment import CustomMazeEnv
# from Patterns import simple_hor, add_pattern, \
#     create_pattern, find_real_best_pattern, action_graph, \
#     merge_trajectories, st_act_trajectories, trajectory_to_graph, add_reward
from Patterns2 import find_real_best_pattern, apply_pattern
from utils import create_img_list, image_generator, image_to_graph
from Execution import train
from vis import plot_graph, plot_graph_with_edge_widths

import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder

np.random.seed(1)



# _____________________Random images________________
images, labels = create_img_list(100, image_generator)

Gt = image_to_graph(images[0, 0], n_classes=2)
print(Gt.number_of_nodes(), Gt.nodes(data=True))


# Example usage

n=2

initG = image_to_graph(images[0, 0], n_classes=2)
env = CustomMazeEnv(initG, images[:n], labels[:n], goal_nodes=['c_0','c_1'])
print(images[0, 0], env.labels)
#images[0, 0] = np.array([[1,1],[0,0]])
env.input(images[0, 0], labels[0])
#add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.all(x)))

pattern = nx.DiGraph()
pattern.add_edges_from([(0, 1)])  # active part
#add_pattern(env, pattern, rule=simple_hor, activation=lambda x: int(np.any(x)))
#propogate_signal(env)
print(env.G.nodes(data=True))






env = CustomMazeEnv(image_to_graph(images[0, 0], n_classes=2), images[:n], labels[:n], goal_nodes=['c_0', 'c_1'])
agent = QLearningAgent(env.action_space.n, alpha=0.5, gamma=0.9, epsilon=0.5)
episode_list, reward_list, agent = train(agent, env, episodes=20)

env2 = CustomMazeEnv(image_to_graph(images[0, 0], n_classes=2), images[:n], labels[:n], goal_nodes=['c_0', 'c_1'])
mem_agent = QLearningAgent(env2.action_space.n, alpha=0.5, gamma=0.9, epsilon=0.5)
mem_agent.norm_rand = True
m_episode_list, m_reward_list, m_mem_agent = train(mem_agent, env2, episodes=200)
#print(env2.replay_buffer)
#xx
# After training, you can evaluate the agent's performance
print("Training finished.\n")
#print(f"Results after {episodes} episodes:")
print(f"Average timesteps per episode: {np.mean(episode_list)}")
#print(f"Average penalties per episode: {total_penalties / episodes}")
print(f"Average reward per episode: {np.mean(reward_list[-600:])}")
mem_agent.qt.print_q_table()


psc0 = find_real_best_pattern(env2, sub_pattern=[])
#psc = find_real_best_pattern(env2, pattern=['p_0_0*', 'p_0_1'])
print(psc0[0][0])
episode_list, reward_list, agent = train(agent, env, episodes=200, patterns=psc0[0][0])
# problem, each time pattern repeat creation / or work with propogation
# how to add more and more patterns?
plt.plot(reward_list, label='agent')
plt.plot(m_reward_list, label='mem_agent')
plt.legend()
plt.show()

print(env2.replay_buffer)
print(agent.qt.q_table)
#Gg = create_pattern(env2, agent)
#print(Gg.edges(data=True))


xx
#Ga = action_graph(env, agent)
st_act_traj = st_act_trajectories(env)
print(st_act_traj)
mt = merge_trajectories(st_act_traj, n=3)
#Gt = trajectory_to_graph(mt)
print(mt)
Gt = add_reward(env, mt[1])
print(Gt.edges(data=True))
plot_graph(Gt, edge_labels='weight', font_size=10)
# xx
Ga = trajectory_to_graph(merge_trajectories(st_act_traj)[0])
print(Ga.edges(data=True))
plot_graph(Ga, edge_labels='weight')
#plot_graph(Gg, edge_labels='max')
#plot_graph_with_edge_widths(Gg, edge_labels='mean')
#agent.show_q_table()
#test_agent(CustomMazeEnv, agent)

"""
Problem that agent can't move to p0_0 and then to p0_1 - because in p01 it will not remember that already
been at p00 and it is empty too, so next step will return to p00 and infinite loop, that solve by move to p00 to c1
immediately. 
To solve this is possible convolution layer, or have a second agent internal state that 
save all visited nodes - equal to attention, because we will save not full trajectory but 
find only most important nodes to save.
"""

#_______________________Analize replay buffer_______________________

def pad_trajectories(trajectories, pad_token='_'):
    """Pad the trajectories to the same length with a pad_token."""
    max_length = max(len(trajectory) for trajectory in trajectories)
    return [trajectory + [pad_token] * (max_length - len(trajectory)) for trajectory in trajectories]


import re


def merge_features(df):
    # Create a new DataFrame to store the merged features
    merged_df = pd.DataFrame(index=df.index)

    # Regular expression to match column names and extract the part after 'xN_'
    pattern = re.compile(r'x[0-7]_(.*)')

    # Group columns by the part of the name after 'xN_'
    grouped_columns = {}
    for col in df.columns:
        match = pattern.match(col)
        if match:
            # Extract the part after 'xN_'
            suffix = match.group(1)
            if suffix not in grouped_columns:
                grouped_columns[suffix] = []
            grouped_columns[suffix].append(col)

    # For each group, merge the columns by taking the maximum value
    for suffix, cols in grouped_columns.items():
        merged_df[suffix] = df[cols].max(axis=1)

    return merged_df

def create_one_hot_df(trajectories):
    # One-hot encode the state-action pairs
    encoder = OneHotEncoder(sparse=False)
    one_hot_encoded = encoder.fit_transform(trajectories)
    #print('one_hot_encoded', one_hot_encoded.shape, one_hot_encoded)

    # Create a pandas DataFrame with the one-hot encoded features
    feature_names = encoder.get_feature_names_out()
    df = pd.DataFrame(one_hot_encoded, columns=feature_names)

    return df, feature_names


def fit_forest(trajectories, y_values, column_name='score'):
    df, feature_names = create_one_hot_df(trajectories)
    df = merge_features(df)
    feature_names = list(df.columns)
    # Add the y_value column to the DataFrame
    df[column_name] = y_values

    # Fit a Random Forest classifier to the DataFrame
    X = df.drop(column_name, axis=1)
    y = df[column_name]
    forest = RandomForestClassifier()
    forest.fit(X, y)

    # Extract feature importances
    importances = forest.feature_importances_

    # Create a DataFrame of features and their importances
    feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

    return df, feature_importance_df


def merge_states_non_overlapping(trajectories, n=3):
    """
    Merges each state in the trajectories with the next n states without overlapping.
    The next state to merge starts after n states.

    Parameters:
    - trajectories: A list of trajectories, where each trajectory is a list of states.
    - n: The number of subsequent states to merge with each state.

    Returns:
    - A new list of trajectories with merged states.
    """
    merged_trajectories = []

    for traj in trajectories:
        merged_traj = set()
        i = 0
        while i < len(traj):
            # Merge state i with the next n states
            for j in range(n):
                merged_state = '|'.join(traj[i:i + j + 1])
                merged_traj.add(merged_state)
                #i += n + 1  # Move to the next state after n states
            i += 1
        merged_trajectories.append(list(merged_traj))

    return merged_trajectories

#Example usage:
trajectories = [tr[1] for tr in env.replay_buffer]
merged_trajectories = merge_states_non_overlapping(trajectories, n=2)
trajectories = pad_trajectories(merged_trajectories)
y_values = [int(tr[0] > 4) for tr in env.replay_buffer]
print(trajectories[:3], y_values[:3])

df, feature_importance_df = fit_forest(trajectories, y_values)
#df = merge_features(df)
print(df)
print(feature_importance_df)
for i in df[df['p_1_0*'] == 1].index:
    print(env.replay_buffer[i])
