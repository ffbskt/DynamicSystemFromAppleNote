"""
Data Maker Library for Graph-based Image Processing
This module provides utilities for generating synthetic images and converting them to graph structures.
"""

import numpy as np
import torch
import networkx as nx
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from typing import Tuple, List, Union, Callable, Dict, Any
import matplotlib.animation as animation


class Pattern:
    """
    A class to represent patterns in graph structures.
    
    Attributes:
        base_graph (nx.DiGraph): The base graph structure
        head_graph (nx.DiGraph): The head graph structure
        base_size_not_none (int): Size of non-None nodes in base graph
    """
    
    def __init__(self, base: List[Tuple], head: List[Tuple], data: Dict):
        """
        Initialize Pattern with base nodes, head nodes and node data.
        
        Args:
            base (List[Tuple]): List of base node tuples
            head (List[Tuple]): List of head node tuples
            data (Dict): Dictionary of node attributes
        """
        self.base_graph = self.create_graph(base, data)
        self.head_graph = self.create_graph(head, data)
        self.base_size_not_none = self.find_not_none_size(self.base_graph)

    def find_not_none_size(self, graph: nx.DiGraph) -> int:
        """Count nodes with non-None attributes."""
        size = 0
        for _, node_data in graph.nodes(data=True):
            if not self.is_none_for_any(node_data):
                size += 1
        return size

    @staticmethod
    def is_none_for_any(data: Dict) -> bool:
        """Check if any value in node data is None."""
        return any(v is None for v in data.values())

    @staticmethod
    def create_graph(nodes: List[Tuple], data: Dict) -> nx.DiGraph:
        """Create a graph from nodes and data."""
        graph = nx.DiGraph()
        for node in nodes:
            if len(node) == 2:  # Edge
                graph.add_node(node[0], **data.get(node[0], {}))
                graph.add_node(node[1], **data.get(node[1], {}))
                graph.add_edge(*node)
            elif len(node) == 1:  # Single node
                graph.add_node(node[0], **data.get(node[0], {}))
        return graph


def image_generator(size: List[int] = [2, 2]) -> Tuple[np.ndarray, int]:
    """
    Generate a simple binary image with a single 1 in one row.
    
    Args:
        size: Size of the image [height, width]
    
    Returns:
        Tuple of (image array, label)
    """
    image = np.zeros(size)
    label = np.random.randint(0, 2)
    image[label, np.random.randint(0, size[1])] = 1
    return image, label


def hard_image_generator(size: List[int] = [2, 2]) -> Tuple[np.ndarray, int]:
    """
    Generate more complex binary images with patterns.
    
    Args:
        size: Size of the image [height, width]
    
    Returns:
        Tuple of (image array, label)
    """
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
    return image.reshape(1, 1, size[0], size[1]), label


def create_img_list(n: int, image_generator: Callable = image_generator) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Create a batch of images and labels.
    
    Args:
        n: Number of images to generate
        image_generator: Function to generate individual images
    
    Returns:
        Tuple of (images array, labels tensor)
    """
    img_list = np.zeros((n, 1, 2, 2))
    label_list = []
    for i in range(n):
        img, label = image_generator()
        img_list[i] = img
        label_list.append(label)
    return img_list, torch.tensor(label_list, dtype=torch.long)


def image_to_graph(image: np.ndarray, n_classes: int = 2) -> nx.DiGraph:
    """
    Convert image to graph with named nodes.
    
    Args:
        image: Input image array
        n_classes: Number of class nodes to create
    
    Returns:
        NetworkX DiGraph
    """
    G = nx.DiGraph()
    G.add_node('s', type='start', sign=0)

    height, width = image.shape[:2]
    n_transition_nodes = (height // 4) + 1

    # Add transition nodes
    for i in range(n_transition_nodes):
        trans_node_id = f't_{i}'
        G.add_node(trans_node_id, type='transition', sign=0)
        G.add_edge('s', trans_node_id)

    # Add class nodes
    for i in range(n_classes):
        class_node_id = f'c_{i}'
        G.add_node(class_node_id, type='class', sign=0)

    # Add pixel nodes and connections
    for i in range(height):
        for j in range(width):
            pixel_node_id = f'p_{i}_{j}'
            G.add_node(pixel_node_id, type='pixel', sign=int(image[i, j]))
            
            # Connect to class nodes
            for k in range(n_classes):
                G.add_edge(pixel_node_id, f'c_{k}')
            
            # Connect to neighbors
            if i > 0:
                G.add_edge(f'p_{i-1}_{j}', pixel_node_id)
            if j > 0:
                G.add_edge(f'p_{i}_{j-1}', pixel_node_id)
            if i > 0 and j > 0:
                G.add_edge(f'p_{i-1}_{j-1}', pixel_node_id)
            
            # Connect transition nodes to diagonal pixels
            if i == j:
                trans_node_id = f't_{min(i // 4, n_transition_nodes - 1)}'
                G.add_edge(trans_node_id, pixel_node_id)

    return G


def get_isomorphisms_from(graph: nx.DiGraph, pattern: Pattern) -> List[Dict]:
    """
    Find graph isomorphisms matching the pattern.
    
    Args:
        graph: Target graph to search in
        pattern: Pattern to match
    
    Returns:
        List of dictionaries mapping pattern nodes to graph nodes
    """
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        graph, pattern.base_graph,
        node_match=lambda n1, n2: n1.get('type') == n2.get('type')
    )
    return list(matcher.subgraph_isomorphisms_iter())


def plot_graph(G: nx.DiGraph, name: str = 'Graph', labels_sign: bool = True) -> None:
    """
    Plot a graph with node labels and signs.
    
    Args:
        G: NetworkX graph to plot
        name: Title of the plot
        labels_sign: Whether to show sign values as labels
    """
    plt.figure(figsize=(10, 10))
    if labels_sign:
        labels = {}
        color_map = []
        for node, data in G.nodes(data=True):
            # Create label from sign if available
            if 'sign' in data:
                labels[node] = f"{node}:{data['sign']}"
            else:
                labels[node] = node
            
            # Set color based on node type
            if data.get('type') == 'start':
                color_map.append('green')
            elif data.get('type') == 'transition':
                color_map.append('yellow')
            elif data.get('type') == 'class':
                color_map.append('red')
            elif data.get('type') == 'pixel':
                color_map.append('blue')
            else:
                color_map.append('gray')
        
        # Draw the graph
        pos = nx.spring_layout(G)
        nx.draw_networkx_nodes(G, pos, node_color=color_map)
        nx.draw_networkx_edges(G, pos)
        nx.draw_networkx_labels(G, pos, labels=labels)
    else:
        nx.draw(G, with_labels=True)
    
    plt.title(name)
    plt.show()


def plot_image_and_graph(image: np.ndarray, G: nx.DiGraph, name: str = "Image and Graph") -> None:
    """
    Plot an image and its corresponding graph side by side.
    
    Args:
        image: Input image array
        G: Corresponding NetworkX graph
        name: Title of the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    # Plot image
    ax1.imshow(image, cmap='gray')
    ax1.set_title('Image')
    
    # Plot graph
    pos = nx.spring_layout(G)
    labels = {}
    color_map = []
    
    for node, data in G.nodes(data=True):
        if 'sign' in data:
            labels[node] = f"{node}:{data['sign']}"
        else:
            labels[node] = node
            
        if data.get('type') == 'start':
            color_map.append('green')
        elif data.get('type') == 'transition':
            color_map.append('yellow')
        elif data.get('type') == 'class':
            color_map.append('red')
        elif data.get('type') == 'pixel':
            color_map.append('blue')
        else:
            color_map.append('gray')
    
    nx.draw_networkx_nodes(G, pos, node_color=color_map, ax=ax2)
    nx.draw_networkx_edges(G, pos, ax=ax2)
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax2)
    ax2.set_title('Graph')
    
    plt.suptitle(name)
    plt.show()


def animate_graph_changes(G_list: List[nx.DiGraph], interval: int = 1000) -> None:
    """
    Create an animation showing changes in a sequence of graphs.
    
    Args:
        G_list: List of NetworkX graphs to animate
        interval: Time between frames in milliseconds
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    def update(frame):
        ax.clear()
        G = G_list[frame]
        pos = nx.spring_layout(G)
        labels = {node: f"{node}:{data['sign']}" if 'sign' in data else node 
                 for node, data in G.nodes(data=True)}
        color_map = ['green' if data.get('type') == 'start'
                    else 'yellow' if data.get('type') == 'transition'
                    else 'red' if data.get('type') == 'class'
                    else 'blue' if data.get('type') == 'pixel'
                    else 'gray'
                    for _, data in G.nodes(data=True)]
        
        nx.draw_networkx_nodes(G, pos, node_color=color_map, ax=ax)
        nx.draw_networkx_edges(G, pos, ax=ax)
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax)
        ax.set_title(f'Frame {frame}')
    
    anim = animation.FuncAnimation(fig, update, frames=len(G_list), 
                                 interval=interval, repeat=True)
    plt.show()


# Test functions
def run_tests():
    """Run all tests for the data_maker module."""
    
    def test_image_generator():
        img, label = image_generator()
        assert img.shape == (2, 2)
        assert label in [0, 1]
        assert np.sum(img) == 1
        print("✓ image_generator test passed")

    def test_hard_image_generator():
        img, label = hard_image_generator()
        assert img.shape == (1, 1, 2, 2)
        assert label in [0, 1]
        if label == 1:
            assert 1 <= np.sum(img) <= 2
        else:
            assert np.sum(img) == 1
        print("✓ hard_image_generator test passed")

    def test_create_img_list():
        n = 10
        images, labels = create_img_list(n)
        assert images.shape == (n, 1, 2, 2)
        assert len(labels) == n
        assert all(l in [0, 1] for l in labels)
        print("✓ create_img_list test passed")

    def test_image_to_graph():
        img = np.array([[1, 0], [0, 1]])
        G = image_to_graph(img)
        assert 's' in G.nodes
        assert all(f'c_{i}' in G.nodes for i in range(2))
        assert all(f'p_{i}_{j}' in G.nodes for i in range(2) for j in range(2))
        print("✓ image_to_graph test passed")

    def test_pattern():
        base = [(0,), (1,)]
        head = [(0, 1)]
        data = {0: {'type': 'pixel'}, 1: {'type': 'pixel'}}
        pattern = Pattern(base, head, data)
        assert isinstance(pattern.base_graph, nx.DiGraph)
        assert isinstance(pattern.head_graph, nx.DiGraph)
        print("✓ Pattern class test passed")

    def test_get_isomorphisms():
        # Create a simple pattern
        pattern = Pattern([(0,), (1,)], [(0, 1)], 
                        {0: {'type': 'pixel'}, 1: {'type': 'pixel'}})
        
        # Create a simple graph
        G = nx.DiGraph()
        G.add_node('p_0_0', type='pixel')
        G.add_node('p_0_1', type='pixel')
        G.add_edge('p_0_0', 'p_0_1')
        
        isos = get_isomorphisms_from(G, pattern)
        assert len(isos) > 0
        print("✓ get_isomorphisms_from test passed")

    # Add visualization test
    def test_visualization():
        # Test image and graph visualization
        img = np.array([[1, 0], [0, 1]])
        G = image_to_graph(img)
        
        print("Testing basic graph plotting...")
        plot_graph(G, "Test Graph")
        
        print("Testing image and graph plotting...")
        plot_image_and_graph(img, G, "Test Image and Graph")
        
        print("Testing graph animation...")
        # Create a sequence of graphs with changing signs
        G_list = []
        for i in range(3):
            G_copy = G.copy()
            for node in G_copy.nodes():
                if G_copy.nodes[node]['type'] == 'pixel':
                    G_copy.nodes[node]['sign'] = np.random.randint(0, 2)
            G_list.append(G_copy)
        animate_graph_changes(G_list, interval=1000)
        
        print("✓ Visualization tests completed")

    # Run all tests
    print("Running tests...")
    test_image_generator()
    test_hard_image_generator()
    test_create_img_list()
    test_image_to_graph()
    test_pattern()
    test_get_isomorphisms()
    test_visualization()
    print("\nAll tests passed!")


if __name__ == "__main__":
    run_tests() 