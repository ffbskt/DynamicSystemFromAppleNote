import networkx as nx
import matplotlib.pyplot as plt

def plot_graph_with_edge_widths(G, edge_labels='weight'):
    """
    Plots a NetworkX directed graph in a circular layout with edge widths
    proportional to their weights.

    Parameters:
    - G: A NetworkX DiGraph object.
    """
    # Create a circular layout
    pos = nx.circular_layout(G)

    # Draw the nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', edgecolors='black', node_size=700)

    # Extract edge weights and scale them for visualization
    weights = nx.get_edge_attributes(G, edge_labels)
    # Normalize the weights to use them as widths (optional scaling factor can be applied)
    max_weight = max(weights.values()) if weights else 1
    edge_widths = [weights.get(edge, 1) / max_weight * 4 for edge in G.edges()]  # Scale factor of 4 for visibility

    # Draw the edges with varying widths
    nx.draw_networkx_edges(G, pos, width=edge_widths, arrowstyle='-|>', arrowsize=20)

    # Draw the labels for the nodes
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif')

    # Show the plot
    plt.axis('off')  # Turn off the axis
    plt.show()


def plot_graph(G, edge_labels='weight', font_size=5):
    """
    Plots a NetworkX directed graph in a circular layout with edge weights.

    Parameters:
    - G: A NetworkX DiGraph object.
    """
    # Create a circular layout
    pos = nx.circular_layout(G)

    # Draw the nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', edgecolors='black', node_size=700)

    # Draw the edges
    nx.draw_networkx_edges(G, pos, arrowstyle='-|>', arrowsize=20)

    # Draw the labels for the nodes
    nx.draw_networkx_labels(G, pos, font_size=font_size, font_family='sans-serif')

    # Draw the edge labels (weights)
    edge_labels = nx.get_edge_attributes(G, edge_labels)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')

    # Show the plot
    plt.axis('off')  # Turn off the axis
    plt.show()


# Example usage:
# Assuming 'G' is your NetworkX DiGraph with weights on the edges
# plot_graph(G)
