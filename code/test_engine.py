"""Sanity tests for the engine: merges, scores, moves in all 4 directions."""
import numpy as np
from g2048 import *

def from_grid(g):
    b = 0
    for i, v in enumerate(np.array(g).flatten()):
        r = 0 if v == 0 else int(np.log2(v))
        b |= r << (4 * i)
    return np.uint64(b)

def to_grid(b):
    b = int(b)
    return np.array([0 if (b >> 4*i) & 15 == 0 else 2 ** ((b >> 4*i) & 15) for i in range(16)]).reshape(4, 4)

g = [[2, 2, 4, 4], [0, 2, 0, 2], [8, 0, 8, 16], [2, 2, 2, 2]]
b = from_grid(g)
exp = {2: ([[4, 8, 0, 0], [4, 0, 0, 0], [16, 16, 0, 0], [4, 4, 0, 0]], 4+8+4+16+4+4),
       3: ([[0, 0, 4, 8], [0, 0, 0, 4], [0, 0, 16, 16], [0, 0, 4, 4]], 4+8+4+16+4+4),
       0: ([[2, 4, 4, 4], [8, 2, 8, 2], [2, 0, 2, 16], [0, 0, 0, 2]], 4),
       1: ([[0, 0, 0, 4], [2, 0, 4, 2], [8, 2, 8, 16], [2, 4, 2, 2]], 4)}
for d, (eg, er) in exp.items():
    nb, r = move(b, d, *TABS)
    assert (to_grid(nb) == np.array(eg)).all(), (d, to_grid(nb))
    assert r == er, (d, r, er)
assert to_grid(transpose(transpose(b))).tolist() == g
# spawn frequencies
np.random.seed(0)
@njit
def spawn_stats(n):
    c2 = 0
    for i in range(n):
        s = spawn(np.uint64(0))
        if s == np.uint64(1) or (s & (s - np.uint64(1))) == 0 and max_rank(s) == 1:
            pass
        if max_rank(s) == 1: c2 += 1
    return c2 / n
print('share of 2-spawns', spawn_stats(100000))
print('all engine tests passed')
