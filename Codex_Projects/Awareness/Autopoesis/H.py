"""
create functions that make map.

"""

def f(world_set):
    return world_set + [world_set[-1]]

class F:
    def __init__(self):
        self.i = 0
    def __call__(self, world_set):
        world_set += [self.i]
        self.i += 1
        return world_set


fcollection = [f, F()]
world_set = [1]
for e in range(10):
    for f in fcollection:
        print(f, world_set)
        world_set = f(world_set)

print(world_set)