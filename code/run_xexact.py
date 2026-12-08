"""Play the nneonneo-exact expectimax (g2048.play_many_x) on a seed range, on the board compiled by WALLS;
save per-seed results like run_agent.py (results/games_<label>.json).
Usage: python3 code/run_xexact.py <label> <first_seed> <n_games> [threads]"""
import numpy as np, sys, json, time, numba
from g2048 import TABS, XMOVE, play_many_x

label, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 4
numba.set_num_threads(threads)
seeds = np.arange(s0, s0 + n, dtype=np.int64)
play_many_x(seeds[:1], TABS, XMOVE, 3)  # compile
t = time.time(); out = play_many_x(seeds, TABS, XMOVE, 10 ** 7); dt = time.time() - t
res = dict(label=label, agent='nneonneo-exact', seeds=[s0, s0 + n], threads=threads, wall_sec=round(dt, 1),
           ms_per_move_core=dt * threads / out[:, 2].sum() * 1000,
           score=out[:, 0].tolist(), maxrank=out[:, 1].astype(int).tolist(), moves=out[:, 2].astype(int).tolist())
json.dump(res, open(f'results/games_{label}.json', 'w'))
m = out[:, 1]
print(label, 'games', n, 'wall', round(dt, 1), 's mean score', round(out[:, 0].mean()), 'reach 2048', (m >= 11).mean(),
      '8192', (m >= 13).mean(), '16384', (m >= 14).mean(), flush=True)
