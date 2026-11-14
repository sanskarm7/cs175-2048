"""Usage: python3 run_mcts.py <label> <sims> <C> <K> <first_seed> <n_games> [threads]"""
import sys, json, time, numpy as np, numba
from mcts import *
label = sys.argv[1]; sims, C, K = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); s0, n = int(sys.argv[5]), int(sys.argv[6])
threads = int(sys.argv[7]) if len(sys.argv) > 7 else 2
numba.set_num_threads(threads)
seeds = np.arange(s0, s0 + n, dtype=np.int64)
play_many_mcts(seeds[:1], 10, C, K, TABS, 3)
t = time.time(); out = play_many_mcts(seeds, sims, C, K, TABS, 10**7); dt = time.time() - t
res = dict(label=label, agent='mcts', sims=sims, C=C, K=K, seeds=[s0, s0 + n], threads=threads, wall_sec=round(dt, 1),
           ms_per_move_core=dt * threads / out[:, 2].sum() * 1000,
           score=out[:, 0].tolist(), maxrank=out[:, 1].astype(int).tolist(), moves=out[:, 2].astype(int).tolist())
json.dump(res, open(f'results/games_{label}.json', 'w'))
print(label, 'n', n, 'wall', round(dt, 1), 's mean', round(out[:, 0].mean()), 'r2048', (out[:, 1] >= 11).mean(),
      'r4096', (out[:, 1] >= 12).mean(), 'ms/move', round(res['ms_per_move_core'], 2), flush=True)
