import numpy as np
import networkx as nx



def image_generator(size=[2, 2]):
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    image[label, np.random.randint(0, size[1])] = 1
    return image, label

def hard_image_generator(size=[2, 2]):
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    x = np.random.randint(0, 2)
    y = np.random.randint(0, 2)
    image[x, y] = 1
    if label == 1:
        if np.random.rand() > 0.5:
            image[x, 1-y] = 1
        else:
            image[1-x, y] = 1
    return image.reshape(1,1,size[0],size[1]), label

def create_img_list(n, image_generator=image_generator, size=[2, 2]):
    img_list = np.zeros((n, 1, *size))
    label_list = []
    for i in range(n):
        img, label = image_generator(size)
        img_list[i] = img
        label_list.append(label)
    return img_list, label_list

def image_to_graph2(image, n_classes=2):
    G = nx.DiGraph()
    G.add_node(0, type='start', sign=0)
    n_nodes = 1  # image.shape[0] * image.shape[1] + 1
    last_transition_node = 0
    def node_number(i, j, n_nodes=n_nodes):
        l = image.shape[0]
        return n_nodes + i * l + j + 1
    if images.shape[0] > 4 + n_classes:
        # add transision node from start to diagonal:
        for i in range(images.shape[0] // (4 + n_classes) + 1):
            G.add_node(i + 1, type='transition', sign=0)
            n_nodes += 1
            G.add_edge(0, i + 1)
        last_transition_node = n_nodes
    for l in range(n_nodes, n_nodes + n_classes):
        G.add_node(l, type='label', sign=0)
    n_nodes += n_classes
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            G.add_node(node_number(i, j), type='pixel', sign=int(image[i, j]))
            if i > 0:
                G.add_edge(node_number(i-1, j), node_number(i, j))
            if j > 0:
                G.add_edge(node_number(i, j-1), node_number(i, j))
            if i > 0 and j > 0:
                G.add_edge(node_number(i-1, j-1), node_number(i, j))
            for lab_node in range(last_transition_node, n_nodes): # connect each pixel to all label nodes
                G.add_edge(node_number(i, j), lab_node)
            # add start node
            if i == j:
                trans_node = (i + 1) // last_transition_node
                G.add_edge(trans_node, node_number(i,j))

    return G

def image_to_graph(image, n_classes=2):
    G = nx.DiGraph()
    G.add_node('s', type='start', sign=0)

    height, width = image.shape[:2]
    n_pixels = height * width
    n_transition_nodes = (height // 4) + 1  # Adjust based on your criteria

    # Add transition nodes and connect to start
    for i in range(n_transition_nodes):
        trans_node_id = f't_{i}'
        G.add_node(trans_node_id, type='transition', sign=0)
        G.add_edge('s', trans_node_id)

    # Add class nodes
    for i in range(n_classes):
        class_node_id = f'c_{i}'
        G.add_node(class_node_id, type='class', sign=0)

    # Add pixel nodes, connect to class nodes, and handle diagonal connections
    for i in range(height):
        for j in range(width):
            pixel_node_id = f'p_{i}_{j}'
            G.add_node(pixel_node_id, type='pixel', sign=int(image[i, j]))
            # Connect each pixel to all class nodes
            for k in range(n_classes):
                G.add_edge(pixel_node_id, f'c_{k}')
            # Connect to diagonal pixel if within bounds
            if i > 0:
                G.add_edge(f'p_{i - 1}_{j}', pixel_node_id)
            if j > 0:
                G.add_edge(f'p_{i}_{j - 1}', pixel_node_id)
            if i > 0 and j > 0:
                G.add_edge(f'p_{i - 1}_{j - 1}', pixel_node_id)
            # Connect transition node to diagonal pixels based on some criteria
            if i == j:  # Example criteria, adjust as needed
                trans_node_id = f't_{min(i // 4, n_transition_nodes - 1)}'  # Adjust based on your criteria
                G.add_edge(trans_node_id, pixel_node_id)

    return G

