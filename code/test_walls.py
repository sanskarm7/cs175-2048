"""Wall rule checks. Run with: WALLS=5 NUMBA_CACHE_DIR=/tmp/nc_w5 python3 test_walls.py"""
import os, numpy as np
assert os.environ.get('WALLS') == '5'
from g2048 import *
from test_engine import from_grid, to_grid  # noqa (runs base tests too, but with walls code 15 = wall)
W = 32768  # code 15 shows as 32768 in to_grid; here it means wall
def fg(g):
    return from_grid([[W if v == 'X' else v for v in row] for row in g])
def tg(b):
    return [['X' if v == W else int(v) for v in row] for row in to_grid(b)]
b = fg([[2, 2, 0, 4], [2, 'X', 2, 0], [0, 0, 0, 0], [4, 0, 4, 0]])
assert tg(move(b, 2, *TABS)[0]) == [[4, 4, 0, 0], [2, 'X', 2, 0], [0, 0, 0, 0], [8, 0, 0, 0]], tg(move(b, 2, *TABS)[0])
assert tg(move(b, 3, *TABS)[0]) == [[0, 0, 4, 4], [2, 'X', 0, 2], [0, 0, 0, 0], [0, 0, 0, 8]]
# column 1: 2, X, 0, 0 -> up: 2 stays above the wall; nothing below the wall to move
assert tg(move(b, 0, *TABS)[0]) == [[4, 2, 2, 4], [4, 'X', 4, 0], [0, 0, 0, 0], [0, 0, 0, 0]], tg(move(b, 0, *TABS)[0])
assert tg(move(b, 1, *TABS)[0])[1][1] == 'X'
# walls never become empty, never get a spawn, never count as the max tile
np.random.seed(1); s = init_board()
assert (s >> np.uint64(20)) & np.uint64(15) == 15 and count_empty(s) == 13 and max_rank(s) <= 2
r = play_many(np.arange(1, 21, dtype=np.int64), 1, 1, TABS, HEUR, np.zeros((4, 1), np.float32), TUPLES, 10**6)
print('greedy with wall at cell 5, 20 games, mean score', r[:, 0].mean())
print('wall tests passed')
