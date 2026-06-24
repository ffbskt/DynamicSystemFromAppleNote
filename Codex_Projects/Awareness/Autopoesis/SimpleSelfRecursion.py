from collections import defaultdict

def get_ind_in_list(l, v):
    try:
        return l.index(v)
    except ValueError:
        return None

def rm_eval_mp(obs, mps, rm, f):
    score = defaultdict(int)
    for o in obs:
        for mp in mps:
            score[mp['n']] += rm[f(o, mp[o])]
    return max(score, key=score.get), score

def save_position(maps, epoch_data):
    for map in maps:
        epoch_data[map['n']].append(get_ind_in_list(maps, map))


mp1 = {1: 1, 0: 0, 'n': 'mp1'}
mp2 = {1: 0, 0: 1, 'n': 'mp2'}
#mp3 = {1: 1, 0: 1, 'n': 'mp3'}



rm1 = {1: 1, 0: 0, 'n': 'rm1'}
rm2 = {1: 0, 0: 1, 'n': 'rm2'}
#rm3 = {1: 1, 0: 1, 'n': 'rm3'}

obs = [1, 0, 1]
mps = [mp2, mp1]
rms = [rm1, rm2]
f = lambda obs, out: int(obs == out)

epoch_data = defaultdict(list)
for epoch in range(7):
    save_position(mps, epoch_data)
    save_position(rms, epoch_data)
    # Step 1 top rm eval and later permute mps to best by first rm:
    mmp, first_sc = rm_eval_mp(obs, mps, rms[0], f)
    # Stwp 2 evaluate rm by nR(r_mp=max)
    nR_rm_score = defaultdict(int)
    for rm in rms:
        best_mp, sc = rm_eval_mp(obs, [mps[0]], rm, f)
        nR_rm_score[rm['n']] = sc[best_mp]
    rms = sorted(rms, key=lambda x: nR_rm_score[x['n']], reverse=True)
    mps = sorted(mps, key=lambda x: first_sc[x['n']], reverse=True)

print(epoch_data)
"""
vv
score1 = defaultdict(int)

for o in obs:
    for a in [mp1, mp2, mp3]:
        score1[a['n']] += rm1[f(o, a[o])]

print(score1)

obs = [1, 0, 1]
score2 = defaultdict(int)

for o in obs:
    for a in [mp1, mp2, mp3]:
        score2[a['n']] += rm2[f(o, a[o])]

print(score2)

# Next Reward function
# 1) nR(r) if r == 1 1 else 0 or simple permutation.
nR1 = {1: 1, 0: 0, 'n': 'nR1'}
nR2 = {1: 0, 0: 1, 'n': 'nR2'}

score3n = defaultdict(int)

for o in obs:
    for a in [mp1, mp2, mp3]:
        for r in [rm1, rm2, rm3]:
            score3n[r['n']] += nR1[r[f(o, a[o])]]

print(score3n)




# 2) nR(o)
nR1 = {1: 1, 0: 0, 'n': 'nR1'}
nR2 = {1: 0, 0: 1, 'n': 'nR2'}

score3n = defaultdict(int)

for o in obs:
    for a in [mp1, mp2, mp3]:
        score3n[a['n']] += nR2[rm2[f(o, a[o])]]

print(score3n)

# 3) nR(r, o)



import networkx as nx
import matplotlib.pyplot as plt

def dict_to_graph(d):
    # Create a new graph and set its name
    G = nx.DiGraph(name=d.get('n', ''))


    # Add nodes and edges to the graph
    for key, value in d.items():
        if key != 'n':
            G.add_edge('k' + str(key), 'v' + str(value))

    return G

def plot_graph(G, keys):
    # Draw the graph
    pos = nx.bipartite_layout(G, nodes=['k' + str(k) for k in keys])
    plt.figure()
    nx.draw(G, pos, with_labels=True)

    # Show the plot
    plt.show()


plot_graph(dict_to_graph(mp1), mp1.keys())
"""

# import numpy as np
# from scipy.integrate import odeint
# import matplotlib.pyplot as plt
# from matplotlib.patches import Circle
#
# # Pendulum rod lengths (m), bob masses (kg).
# L1, L2 = 1.0, 1.0
# m1, m2 = 1.0, 1.0
# # Gravitational acceleration (m/s^2).
# g = 9.81
#
# def deriv(y, t, L1, L2, m1, m2):
#     """Return the first derivatives of y = theta1, z1, theta2, z2."""
#     theta1, z1, theta2, z2 = y
#
#     c, s = np.cos(theta1-theta2), np.sin(theta1-theta2)
#
#     theta1dot = z1
#     z1dot = (m2*g*np.sin(theta2)*c - m2*s*(L1*z1**2*c + L2*z2**2) -
#              (m1+m2)*g*np.sin(theta1)) / L1 / (m1 + m2*s**2)
#
#     theta2dot = z2
#     z2dot = ((m1+m2)*(L1*z1**2*s - g*np.sin(theta2) + g*np.sin(theta1)*c) +
#              m2*L2*z2**2*s*c) / L2 / (m1 + m2*s**2)
#
#     return theta1dot, z1dot, theta2dot, z2dot
#
# # Initial conditions: theta1, dtheta1/dt, theta2, dtheta2/dt.
# y0 = np.array([np.pi/2, 0, np.pi/2, 0])
#
# # Time coodinate to solve the ODE for.
# t = np.linspace(0, 10, 250)

# Integrate the ODE using scipy.integrate.
# y = odeint(deriv, y0, t, args=(L1, L2, m1, m2))
#
# def get_xy_coords(p1, p2):
#     """Return the (x, y) coordinates for the pendulums' bobs."""
#     x1 = L1 * np.sin(p1)
#     y1 = -L1 * np.cos(p1)
#     x2 = x1 + L2 * np.sin(p2)
#     y2 = y1 - L2 * np.cos(p2)
#     return (x1, y1), (x2, y2)
#
# # Unpack z and theta as a function of time.
# theta1, theta2 = y[:,0], y[:,2]
#
# # Convert the polar coordinates to Cartesian coordinates.
# x1, y1 = L1 * np.sin(theta1), -L1 * np.cos(theta1)
# x2, y2 = x1 + L2 * np.sin(theta2), y1 - L2 * np.cos(theta2)
#
# # Plot the trajectories of each bob.
# fig, ax = plt.subplots()
# ax.plot(x1, y1, 'r', label='Bob 1')
# ax.plot(x2, y2, 'b', label='Bob 2')
# ax.set_xlabel('X position (m)')
# ax.set_ylabel('Y position (m)')
# plt.legend()
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

# Define the function
def func(y, x):
    # return (y + 3) / y + 1/y**2  -y  - 0.01#- 2.33
    return y/(1 + int((-y - y**2) / y**3) - (-y - y**2) / y**3), 1

# Fixed-point iteration
#y = np.linspace(-20*np.pi, 20*np.pi, 1000)
inp = [(3, 1)]

for _ in range(100):
    inp.append(func(inp[-1][0], inp[-1][1]))

print(inp[:3])
y = [i[0]  for i in inp]
# Plot the function
# plt.figure(figsize=(8, 6))
# plt.plot(y)
# plt.title('Plot of y = -y + x/2, x = x+y/(x-y)')
# plt.xlabel('time')
# plt.ylabel('y value')
# plt.grid(True)
# plt.show()

import numpy as np
import matplotlib.pyplot as plt

def mandelbrot(c, max_iter):
    z = c
    for n in range(max_iter):
        if abs(z) > 2:
            return n
        z = z*z + c/2 +1/z
    return max_iter

def draw_mandelbrot(xmin,xmax,ymin,ymax,width,height,max_iter):
    r1 = np.linspace(xmin, xmax, width)
    r2 = np.linspace(ymin, ymax, height)
    return (r1,r2,np.array([[mandelbrot(complex(r, i),max_iter) for r in r1] for i in r2]))

def plot_mandelbrot(xmin,xmax,ymin,ymax,width,height,max_iter):
    d = draw_mandelbrot(xmin,xmax,ymin,ymax,width,height,max_iter)
    plt.imshow(d[2], extent=(xmin, xmax, ymin, ymax))
    plt.show()

#plot_mandelbrot(-2.0,1.0,-1.5,1.5,100,100,256)

import matplotlib.pyplot as plt

fig, ax = plt.subplots()

# Draw nested circles and add labels
for i in range(4, 0, -1):
    circle = plt.Circle((0.5, 0.5), i*0.3, fill=False)
    ax.add_artist(circle)
    ax.text(0.5, 0.5 + i*0.3, f'Memory {i}', ha='center', va='center')

    circle_outside = plt.Circle((0.1+ (i) * 0.4, 0.1 + (i) * 0.1), 0.1, fill=True)
    ax.add_artist(circle_outside)
    ax.text(0.1+ i * 0.4, 0.1 + i * 0.2, 'Observation', ha='center', va='center')

# Draw an object outside the circles

ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect('equal', adjustable='box')

plt.show()