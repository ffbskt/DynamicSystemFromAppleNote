
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random

seq = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]
out = []
transitions = {'seq': 'out', 1: 1, 2: 2, 3: 3}


where2where = [None]
for act in range(10):
    local_vars = locals()
    for tr in transitions:
        if where2where[-1] is None:

            #print(local_vars)
            if tr not in local_vars and transitions[tr] != local_vars[transitions[tr]]:
                continue
            else:
                where2where.append((tr, transitions[tr]))
                break
        else:
            from_where = where2where[-1][0]
            to_where = where2where[-1][1]
            for i, s in enumerate(local_vars[from_where]):
                if s == tr:
                    local_vars[to_where].append((transitions[s], i))

print(where2where, out)

# ______Create graph____________________

import networkx as nx
from Graph.GraphTransformation import NodeCollection

G = nx.DiGraph()
nc = NodeCollection()
nc.add_new_node('seq')
G.add_node('$', type='seq')

def seq_to_G(seq, G):
    for i, s in enumerate(seq):
        G.add_node(i, type='seq', sign=s)
        G.add_edge(i-1, i)
    return G