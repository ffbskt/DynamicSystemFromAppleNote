from Environment_img import GEnv, create_img_list, image_generator
from Agent import Agent, count_graphs, count_prob_gcount
import numpy as np
import matplotlib.pyplot as plt
from Graph_visual import visualise_sign_graph, draw_forest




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
            # print(state, action, reward, next_state)
            agent.save(state[0], action, reward, next_state[0], done)
            # agent.update()
            state = next_state
            e += 1
            r += reward
        episode_list.append(e)
        t = int(np.sqrt(episodes))
        if i % 10 == 0:  # t
            # print(f'Episode {i}, reward: {np.mean(reward_list[-30:])}, steps: {e}, epsilon: {agent.epsilon}')
            # print(agent.q_table['p_0_0'])
            # if agent.epsilon > 0.1:
            #    agent.epsilon *= 0.95
            reward_list.append(r / 10)  # / t)
            r = 0

    return episode_list, reward_list, agent


np.random.seed(1)
n = 10
# _______MNIST_______
# from mnist import load_mnist, get_samples, plot_example, downsample
#
# X_train, X_test, y_train, y_test = load_mnist(1000, split=0.25, transform_binary=True)
# X_train, y_train = get_samples(X_train, y_train, samples=[0, 1])
# print(X_train.shape, X_train[0][320:324])
# #plot_example(X_train, y_train)
# images, labels = X_train[:n].reshape(n, 1, 28, 28), y_train[:n]
# images = downsample(images, k_compression=4)

# ___________________

images, labels = create_img_list(n, image_generator=image_generator, size=[2, 2])
env = GEnv(images, labels, start_node='s', n_classes=2, goal_nodes=['c_0', 'c_1'])
agent = Agent(4, alpha=0.1, gamma=0.9, epsilon=0.5, mem_size=0)

episode_list, reward_list, agent = train(agent, env, episodes=20)
#print(agent.prob)
#print(episode_list)
#plt.plot(reward_list)
#plt.show()
for i in images:
    print(np.argmax(i), end=', ')
#print(agent.G.nodes(data=True))
print(len(agent.G.nodes))


# visualise_sign_graph(agent.G)
count_g = count_graphs(agent.G)
print(count_g)

#_____________Join nodes by sign_____________
"""
Simple example how we can compress graph safety. If we have linear patterns that does not intersect with labels sets
 we could join them by sign to one node. This could imitate Qtable.
 Problem to draw a graph with it.
 ?? What to do if we have pattern ..a..b.. 
"""
import networkx as nx
H = agent.G.copy()

def join_nodes(G, newG, join_sign):
    nodes_to_join = [node for node, sign in nx.get_node_attributes(G, 'sign').items() if sign == join_sign]
    join_node = len(H.nodes) + np.random.randint(1000, 2000)
    newG.add_node(join_node, sign=join_sign)
    #print(newG.nodes())
    for node in nodes_to_join:
        #print(node, join_node, H.edges(data=True))
        newG = nx.contracted_nodes(newG, join_node, node, self_loops=False)
    return newG


#H = join_nodes(agent.G, H, -1.0)
#H = join_nodes(agent.G, H, -0.95)
#H = join_nodes(agent.G, H, '1')
H = join_nodes(agent.G, H, 0)
print(len(H.nodes), len(agent.G.nodes))
print(H.nodes(data=True))
print(H.nodes[116], [(H.nodes[n]['sign'], n) for n in  list(H.predecessors(116))] )




#draw_forest(largest_weakly_connected_subgraph(H))
visualise_sign_graph(H)
# ---------------------------------------------------------------------------------------

for k, v in count_prob_gcount(count_g)[0].items():

    #print(v, k, agent.count_times[k], end=', ')
    if v > 0.4:
        print('\nPattern:', v, k, agent.count_times[k])
