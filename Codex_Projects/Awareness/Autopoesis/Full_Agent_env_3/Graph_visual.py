import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as colors
import matplotlib.cm as cm
from Euclidean_distance_G import optimize_position


def visualize_graph(G, name='Graph', labels=None):
    pos = nx.spring_layout(G)  # positions for all nodes
    # nodes
    nx.draw_networkx_nodes(G, pos, node_size=300)
    # edges
    if labels:
        nx.draw_networkx_edges(G, pos, edge_color='b', labels=labels)  # Draw edges
        nx.draw_networkx_labels(G, pos, labels=labels)  # Draw node labels
    else:
        nx.draw_networkx_edges(G, pos)  # Draw edges
        nx.draw_networkx_labels(G, pos)  # Draw node labels
    plt.title(name)
    # Show the plot
    plt.show()


def plot_graph_img(G, type=None):
    """
    Plot the graph with nodes of type 'next_state' on one horizontal line and other nodes on a second horizontal line.
    Each node is labeled by its 'sign' attribute.

    :param G: NetworkX graph object
    """
    # Position nodes based on their type
    if type is not None:
        type_nodes = [node for node, data in G.nodes(data=True) if data['type'] in type]
        G = G.subgraph(type_nodes)
    pos = {'s': (0,0), 'c_0': (-0.1,0), 'c_1': (0,-0.1)}
    x_st = 0.15
    y_st = -0.15
    for node, data in G.nodes(data=True):
        if 'j' in node:
            pos[node] = (x_st, 0)
            x_st += 0.1
        elif 'i' in node:
            pos[node] = (0, y_st)
            y_st -= 0.1
    pos['b'] = (x_st, y_st)
    for node, data in G.nodes(data=True):
        if 'p' in node:
            x_cord = node.split('_')[2]
            y_cord = node.split('_')[1]
            pos[node] = (0.1 + 0.1 * int(x_cord), -0.1 - 0.1 * int(y_cord))


    # Use the mapping to set node colors based on their 'type' attribute
    node_colors = []
    for node in G.nodes:
        if 'b' in G.successors(node):
            node_colors.append('yellow')
        else:
            node_colors.append('blue')
    #node_colors = None#[types_colors[data['type']] for node, data in G.nodes(data=True)]

    nx.draw(G, pos, with_labels=True, labels={node: node for node, data in G.nodes(data=True)},
            node_color=node_colors,
            node_size=500, font_size=10, font_weight='bold')

    # Show the plot
    plt.show()


def visualise_sign_graph(G):
    pos = {}
    x = 0
    y = 0
    for node, data in G.nodes(data=True):

        if next(G.predecessors(node), None) is None:
            x = 0
            y += 1
            pos[node] = np.array([x, y])

        else:
            pos[node] = np.array([x, y+ (-0.5) * (x % 2)])
        x += 1
        #print(x, y)
    #pos = dfs_layout(G, 0)
    # pos = nx.spectral_layout(G)
    # print(len(pos), len(G.nodes), pos)
    nx.draw(G, pos, with_labels=True, labels={node: G.nodes[node]['sign'] for node in G.nodes()},
            node_size=500, font_size=10, font_weight='bold')
    plt.show()


def dfs_layout(G, start_node):
    # Perform DFS traversal to get nodes in DFS order
    dfs_order = list(nx.dfs_preorder_nodes(G, source=start_node))

    # Create a position dictionary
    pos = {}
    for i, node in enumerate(dfs_order):
        pos[node] = (i, 0)  # Position nodes in a horizontal line based on DFS order

    return pos


def draw_forest(G):
    # Check if the graph is a forest (a collection of trees)
    if not nx.is_forest(G):
        raise ValueError("The graph is not a forest (a collection of trees).")

    # Get the list of all trees in the forest
    trees = list(nx.weakly_connected_components(G))

    # Create a layout for each tree
    pos = {}
    for i, tree in enumerate(trees):
        subgraph = G.subgraph(tree)
        tree_pos = nx.spring_layout(subgraph)
        # Offset each tree's position to avoid overlap
        offset = i * 3
        for node in tree_pos:
            tree_pos[node] += offset
        pos.update(tree_pos)

    # Draw the graph
    plt.figure(figsize=(12, 12))
    nx.draw(G, pos, with_labels=True, node_size=500, node_color="skyblue", font_size=10, font_weight="bold",
            edge_color="gray")
    plt.title("Forest of Trees")
    plt.show()

#_____________________ Plot Tree_________________________
def hierarchy_pos(G, root=None, width=1., vert_gap=0.2, vert_loc=0, xcenter=0.5):
    pos = _hierarchy_pos(G, root, width, vert_gap, vert_loc, xcenter)
    return pos

def _hierarchy_pos(G, root, width=1., vert_gap=0.2, vert_loc=0, xcenter=0.5, pos=None, parent=None, parsed=[]):
    if pos is None:
        pos = {root: (xcenter, vert_loc)}
    else:
        pos[root] = (xcenter, vert_loc)
    children = list(G.neighbors(root))
    if not isinstance(G, nx.DiGraph) and parent is not None:
        children.remove(parent)
    if len(children) != 0:
        dx = width / len(children)
        nextx = xcenter - width/2 - dx/2
        for child in children:
            nextx += dx
            pos = _hierarchy_pos(G, child, width=dx, vert_gap=vert_gap, vert_loc=vert_loc-vert_gap, xcenter=nextx, pos=pos, parent=root, parsed=parsed)
    return pos

def get_node_colors(G):
    n_values = [G.nodes[node]['n'] for node in G.nodes()]
    norm = colors.Normalize(vmin=min(n_values), vmax=max(n_values))
    cmap = plt.cm.coolwarm
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    return [cmap(norm(n)) for n in n_values], cmap, sm

def plot_mcts(G):
    pos = hierarchy_pos(G, root=0)
    colors, cmap, sm = get_node_colors(G)

    plt.figure(figsize=(10, 8))
    nx.draw(G, pos=pos, with_labels=True, node_size=300, node_color=colors, font_size=10,
            font_weight='bold', arrows=False,
            labels={node: G.nodes[node]['sign'] for node in G.nodes()}, )
    plt.title("Hierarchical Tree Layout")
    cbar = plt.colorbar(sm)
    cbar.set_label('Heat distribution of n')

    plt.show()

def n2s(G, n):
    return G.nodes[n]['sign']


def grid_layout(G, grid_size=None):
    """
    Position nodes in a fixed grid layout.

    Parameters:
    G (networkx.Graph): The graph to be laid out.
    grid_size (tuple): The dimensions of the grid (rows, cols). If None, it will be calculated.

    Returns:
    dict: A dictionary of positions keyed by node.
    """
    n = len(G.nodes())

    if grid_size is None:
        # Calculate grid size (rows, cols) to fit all nodes
        rows = int(np.ceil(np.sqrt(n)))
        cols = int(np.ceil(n / rows))
    else:
        rows, cols = grid_size

    pos = {}
    for i, node in enumerate(G.nodes()):
        if isinstance(G.nodes[node]['sign'], str):
            #print(node,)
            row = (len(pos)) // cols
            col = (len(pos)) % cols
            pos[node] = (col, -row)  # Negative row to make the layout top-down
    for i, node in enumerate(G.nodes()):
        if not isinstance(G.nodes[node]['sign'], str):
            row = (len(pos)) // cols
            col = (len(pos)) % cols
            pos[node] = (col, -row)  # Negative row to make the layout top-down

    return pos

def pos_list(pos):
    ind2k = {}
    pos_list = []
    for i, kv in enumerate(pos.items()):
        ind2k[i] = kv[0]
        pos_list.append(kv[1])
    return pos_list, ind2k


def plot_graph_act_img(G, type=None, optimize=False, noize=0):
    """
    Plot the graph with nodes of type 'next_state' on one horizontal line and other nodes on a second horizontal line.
    Each node is labeled by its 'sign' attribute.

    :param G: NetworkX graph object
    """
    # Position nodes based on their type
    if type is not None:
        type_nodes = [node for node, data in G.nodes(data=True) if data['type'] in type]
        G = G.subgraph(type_nodes)
    pos = grid_layout(G)
    for k in pos:
        pos[k] += np.random.rand(2) * noize
    if optimize:
        pos_opt_list, score = optimize_position(np.array(list(pos.values())))
        pos = {k: pos_opt_list[i] for i, k in enumerate(pos.keys())}

    # Use the mapping to set node colors based on their 'type' attribute

    #node_colors = None#[types_colors[data['type']] for node, data in G.nodes(data=True)]

    nx.draw(G, pos, with_labels=True, labels={node: n2s(G, node) for node, data in G.nodes(data=True)},
            # node_color=node_colors,
            node_size=500, font_size=10, font_weight='bold')

    # Show the plot
    plt.show()
