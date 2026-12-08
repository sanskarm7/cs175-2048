"""Wall support of the nneonneo-exact expectimax. Run with walls on, e.g.
WALLS=5 NUMBA_CACHE_DIR=/tmp/nc_w5 python3 code/test_xexact_walls.py
1. HEUR32 (float32) equals the float64 segment heuristic HEUR on every one of the 65,536 rows, up to float32 rounding
   (|difference| <= 1e-6 x the 200,000 lost-penalty constant, the scale of the terms being added).
2. count_distinct ignores walls.
3. A short game on tuning seeds runs and no tile above 16384 appears."""
import numpy as np, os
from g2048 import HEUR, HEUR32, HAS_WALLS, WALL_BOARD, WALL_CELLS, count_distinct, play_one_x, TABS, XMOVE

assert HAS_WALLS and WALL_CELLS, 'run with WALLS set to wall cells'
rel = np.abs(HEUR32.astype(np.float64) - HEUR) / 200000.0
wall_rows = [r for r in range(65536) if any(((r >> (4 * i)) & 15) == 15 for i in range(4))]
print(f'1. HEUR32 vs HEUR: max difference {rel.max():.2e} of 200,000 over all rows ({len(wall_rows):,} rows hold a wall)')
assert rel.max() < 1e-6
b = WALL_BOARD | np.uint64(1) << np.uint64(4 * [c for c in range(16) if c not in WALL_CELLS][0])
assert count_distinct(b) == 1, count_distinct(b)
print('2. count_distinct: a board with walls and one tile counts 1 distinct tile')
s, m, mv, leaves, hits = play_one_x(2_000_001, TABS, XMOVE, 300)
assert m <= 14
print(f'3. 300-move game on tuning seed 2,000,001: score {s:.0f}, max rank {m}, {mv} moves, {leaves} leaf evaluations')
print('all nneonneo-exact wall checks passed')
