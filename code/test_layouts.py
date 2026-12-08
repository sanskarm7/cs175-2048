"""Checks for training on several wall layouts (ntuple2.td_train_delayed_multi, WALLS=-).
1. Training on the build with a fixed wall (WALLS=5) and on the rules-only build (WALLS=-) with starts=[wall at 5]
   gives bit-identical weights.
2. With starts = [none, cell 0, cell 1], game g starts on layout (seed0 + g) % 3 and the walls never move or vanish.
Usage: python3 code/test_layouts.py   (runs itself in two subprocesses with their own numba cache folders)"""
import os, sys, subprocess, hashlib, tempfile

if len(sys.argv) == 1:
    here = os.path.dirname(os.path.abspath(__file__)); tmp = tempfile.mkdtemp()
    def run(walls, mode):
        env = dict(os.environ, WALLS=walls, NUMBA_CACHE_DIR=os.path.join(tmp, walls.replace(',', '_').replace('-', 'rules')))
        return subprocess.run([sys.executable, __file__, mode], env=env, capture_output=True, text=True, check=True).stdout.split()
    a = run('5', 'fixed'); b = run('-', 'multi5')
    assert a[0] == b[0], f'weights differ: {a[0]} vs {b[0]}'
    print(f'1. fixed wall build == rules-only build with starts=[cell 5]: identical weights ({a[0][:12]}, {a[1]} weights touched)')
    c = run('-', 'mix')
    print('2.', ' '.join(c))
    print('all layout checks passed')
    raise SystemExit

import numpy as np
from numba import njit
from g2048 import TABS, TUPLES, spawn, move, WALL_BOARD, HAS_WALLS
from ntuple2 import td_train_delayed, td_train_delayed_multi, new_weights2

wall = lambda cells: np.uint64(sum(15 << (4 * c) for c in cells))
mode = sys.argv[1]
assert HAS_WALLS
if mode in ('fixed', 'multi5'):
    W, L = new_weights2(); E, A = np.zeros_like(W), np.zeros_like(W); d1 = np.zeros(1, np.float32)
    if mode == 'fixed':
        td_train_delayed(200, 9_400_000, 1, 0.0, 1.0, 0.5, 3, 0, W, L, E, A, d1, d1, TUPLES, TABS, 100)
    else:
        td_train_delayed_multi(200, 9_400_000, np.array([wall([5])], np.uint64), 1, 0.0, 1.0, 0.5, 3, 0, W, L, E, A, d1, d1, TUPLES, TABS, 100)
    print(hashlib.sha256(W.tobytes()).hexdigest(), int((W != 0).sum()))
else:
    starts = np.array([0, wall([0]), wall([1])], np.uint64)

    @njit(cache=False)
    def walls_kept(seed, start, tabs):
        """Play random legal moves from this start; return True if the wall cells stay walls on every board."""
        LEFT, RIGHT, SCORE = tabs
        np.random.seed(seed)
        b = spawn(spawn(start))
        for _ in range(5000):
            for i in range(16):
                if (start >> np.uint64(4 * i)) & np.uint64(15) == 15 and (b >> np.uint64(4 * i)) & np.uint64(15) != 15:
                    return False
            moved = False
            for d in np.random.permutation(4):
                nb, r = move(b, d, LEFT, RIGHT, SCORE)
                if nb != b:
                    b = spawn(nb); moved = True; break
            if not moved:
                return True
        return True

    seen = [0, 0, 0]
    for g in range(300):
        k = (9_500_000 + g) % 3
        assert walls_kept(9_500_000 + g, starts[k], TABS), f'wall moved in game {g}'
        seen[k] += 1
    W, L = new_weights2(); E, A = np.zeros_like(W), np.zeros_like(W); d1 = np.zeros(1, np.float32)
    log = td_train_delayed_multi(300, 9_500_000, starts, 1, 0.0, 1.0, 0.5, 3, 0, W, L, E, A, d1, d1, TUPLES, TABS, 100)
    assert np.isfinite(W).all()
    print(f'mixed layouts: games per layout (none, cell 0, cell 1) = {seen}; walls stayed in place in all 300 random games;',
          f'300-game mixed training finite, mean score per 100 games {[int(x) for x in log[:, 0]]}')
