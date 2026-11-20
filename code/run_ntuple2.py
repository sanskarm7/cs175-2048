"""Play an ntuple2 network (greedy depth 1, or expectimax depth 2+) on a seed range; save per-seed results in the
same format as run_agent.py (results/games_<label>.json), so analyze.py works unchanged.
Usage: python3 code/run_ntuple2.py <label> <weights.npz> <depth> <first_seed> <n_games> [threads]"""
import numpy as np, sys, json, time, numba
from g2048 import TABS, TUPLES
from ntuple2 import play_many2

label, wpath, depth, s0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
numba.set_num_threads(threads)
z = np.load(wpath); W, L = z['W'], z['L']
use_lt = int(z['use_lt'])
seeds = np.arange(s0, s0 + n, dtype=np.int64)
play_many2(seeds[:1], depth, W, L, use_lt, TUPLES, TABS, 5)  # compile
t = time.time(); out = play_many2(seeds, depth, W, L, use_lt, TUPLES, TABS, 10 ** 7); dt = time.time() - t
res = dict(label=label, agent='ntuple2', depth=depth, weights=wpath, large_tile=use_lt, seeds=[s0, s0 + n], threads=threads,
           wall_sec=round(dt, 1), ms_per_move_core=dt * threads / out[:, 2].sum() * 1000,
           score=out[:, 0].tolist(), maxrank=out[:, 1].astype(int).tolist(), moves=out[:, 2].astype(int).tolist())
json.dump(res, open(f'results/games_{label}.json', 'w'))
m = out[:, 1]
print(label, 'games', n, 'mean score', round(out[:, 0].mean()), 'reach 2048', (m >= 11).mean(), '8192', (m >= 13).mean(),
      '16384', (m >= 14).mean(), flush=True)
