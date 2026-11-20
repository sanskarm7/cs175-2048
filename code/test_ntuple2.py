"""Checks for ntuple2.py (run from the repo root; uses the trained weights in WEIGHTS for tests 1 and 4).
Usage: WEIGHTS=weights/nt2m_r0_latest.npy python3 code/test_ntuple2.py"""
import os, numpy as np
from g2048 import TABS, TUPLES, HEUR, nt_eval, td_train, new_weights, play_many
from ntuple2 import eval2, lt_index, td_train2, play_many2, new_weights2

wpath = os.environ.get('WEIGHTS', 'weights/nt2m_r0_latest.npy')
W = np.load(wpath)
Lz = np.zeros(8 ** 5, np.float32)
dummy2 = np.zeros((1, 1), np.float32); dummy1 = np.zeros(1, np.float32)
rng = np.random.default_rng(0)

# 1. eval2 without the large-tile feature equals nt_eval exactly
boards = [np.uint64(sum(int(rng.integers(0, 14)) << (4 * i) for i in range(16))) for _ in range(2000)]
assert all(eval2(b, W, Lz, 0, TUPLES) == nt_eval(b, W, TUPLES) for b in boards)
print('1. eval2 == nt_eval on 2000 random boards')

# 2. large-tile index: two 2048s (rank 11) and one 8192 (rank 13) -> 2 + 8**2 * 1 = 66; counts cap at 7
b = np.uint64((11 << 0) | (11 << 4) | (13 << 8) | (1 << 12))
assert lt_index(b) == 66, lt_index(b)
b = np.uint64(sum(11 << (4 * i) for i in range(16)))  # sixteen 2048s -> capped at 7
assert lt_index(b) == 7, lt_index(b)
print('2. lt_index correct (counts and cap)')

# 3. td_train2 with mode 0, lambda 0, no large-tile feature reproduces td_train bit for bit
Wa = new_weights(); Wb, Lb = new_weights2()
la = td_train(300, 9_000_000, 0.4, Wa, TUPLES, TABS, 100)
lb = td_train2(300, 9_000_000, 0, 0.4, 0.0, 0.0, 0, Wb, Lb, dummy2, dummy2, dummy1, dummy1, TUPLES, TABS, 100)
assert np.array_equal(Wa, Wb) and np.array_equal(la, lb)
print('3. td_train2 (plain TD, lambda 0, no feature) == td_train: identical weights and logs after 300 games')
del Wa, Wb

# 4. play_many2 reproduces play_many with the n-tuple agent (agent 11) at depth 1 and 2
seeds = np.arange(4_100_001, 4_100_031, dtype=np.int64)
for depth in (1, 2):
    ref = play_many(seeds, 11, depth, TABS, HEUR, W, TUPLES, 10 ** 7)
    new = play_many2(seeds, depth, W, Lz, 0, TUPLES, TABS, 10 ** 7)
    assert np.array_equal(ref[:, :3], new[:, :3]), depth
print('4. play_many2 == play_many (agent 11) at depth 1 and 2 on 30 games')
del W

# 5. TC + lambda 0.5 + large-tile feature: short run stays finite and step sizes adapt (below 1)
Wc, Lc = new_weights2(); E = np.zeros_like(Wc); A = np.zeros_like(Wc); EL = np.zeros_like(Lc); AL = np.zeros_like(Lc)
lc = td_train2(500, 9_100_000, 1, 0.0, 1.0, 0.5, 1, Wc, Lc, E, A, EL, AL, TUPLES, TABS, 100)
assert np.isfinite(lc).all() and np.isfinite(Wc).all() and np.isfinite(Lc).all()
touched = A > 0
rate = np.abs(E[touched]) / A[touched]
assert touched.sum() > 0 and rate.mean() < 1.0 and (Lc != 0).sum() > 0
print(f'5. TC run: finite; {touched.sum():,} weights touched, mean step factor |E|/A = {rate.mean():.3f} (< 1); '
      f'{(Lc != 0).sum()} large-tile entries learned; mean score per 100 games: {[round(x) for x in lc[:, 0]]}')
print('all ntuple2 checks passed')
