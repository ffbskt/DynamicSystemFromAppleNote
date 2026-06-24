"""
create pattern X-any-text-X and XY-any-text-Y-any-text-Y
"""
#
# import re
#
# # Define the text to search
# text = "rsAbcAdb"
#
# # Define the pattern to match 'X-any-text-X' where X is the same character
# pattern = r'([a-zA-Z]).*?\1'
#
# # Find all matches in the text
# matches = re.finditer(pattern, text)
#
# # Print the matches
# print(matches)
# for match in matches:
#     print("Match found:", match.group(0))


import networkx as nx
from networkx.algorithms.isomorphism import DiGraphMatcher

# Create the main graph G
G = nx.DiGraph()
G.add_edges_from([
    (1, 2), (2, 3), (3, 4),  # Chain
    (5, 6), (6, 7), (7, 8),  # Another chain
    (9, 10)  # Isolated edge
])

# Create the pattern graph
pattern = nx.DiGraph()
pattern.add_node(1, sign='A')  # Single node pattern with attribute 'sign'

# Define the node matching function
def node_match(n1, n2):
    # Check if n1 in G has no incoming edges and compare the 'sign' attribute
    print(n1, n2, G.in_degree(n1))
    return G.in_degree(n1) == 0 #and n1['sign'] == n2['sign']

# Use DiGraphMatcher to find the pattern
matcher = DiGraphMatcher(G, pattern, node_match=node_match)
matches = list(matcher.subgraph_isomorphisms_iter())

# Print the matches
print("Matches found:", matches)