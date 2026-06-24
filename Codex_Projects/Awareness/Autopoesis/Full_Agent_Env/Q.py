import utils
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

matrix = np.zeros((9, 9), dtype=int)

# Number 3 representation (adjust as needed)
matrix[0, 1:8] = 1
matrix[1, 0] = 1
matrix[1, 8] = 1
matrix[2, 0] = 1
matrix[2, 8] = 1
matrix[3, 0] = 1
matrix[3, 8] = 1
matrix[4, 1:8] = 1
matrix[5, 8] = 1
matrix[6, 8] = 1
matrix[7, 8] = 1
matrix[8, 1:8] = 1

# Display the matrix

def col_plot(G, name='Graph', labels_sign=True):
    # Create a dictionary of node labels, using the 'data' attribute
    if labels_sign:
        labels = {}
        color_map = []
        for node, data in G.nodes(data=True):
            if 'sign' in data:
                labels[node] = data['sign']
            else:
                print("Error: no 'sign' in node data", node, data)
            if data['type'] == 'control_function':
                color_map.append('green')
            else:
                color_map.append('blue')
        # Draw the graph
        pos = nx.spring_layout(G)
        nx.draw_networkx_nodes(G, pos, node_color=color_map)  # Draw nodes with color
        nx.draw_networkx_edges(G, pos)  # Draw edges
        nx.draw_networkx_labels(G, pos, labels=labels)  # Draw node labels
    else:
        nx.draw(G, with_labels=True)
    plt.title(name)
    # Show the plot
    print(11)
    plt.show()



print(matrix)

G = utils.image_to_graph(matrix)
print(G)

col_plot(G, labels_sign=False)