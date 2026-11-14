"""Play one agent on a range of seeds; save per-seed results.
Usage: python3 run_agent.py <label> <agent: random|greedy|corner|heur|ntuple> <depth> <first_seed> <n_games> [weights.npy|heur_weights.json] [threads]"""
import numpy as np, sys, json, time, numba
from g2048 import *
label, agent, depth, s0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
extra = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != '-' else None
threads = int(sys.argv[7]) if len(sys.argv) > 7 else 4
numba.set_num_threads(threads)
W = np.zeros((4, 1), np.float32); H = HEUR
if extra and extra.endswith('.npy'):
    W = np.load(extra)
elif extra and extra.endswith('.json'):
    H = build_heur_table(json.load(open(extra)))
seeds = np.arange(s0, s0 + n, dtype=np.int64)
play_many(seeds[:1], AGENTS[agent], depth, TABS, H, W, TUPLES, 5)  # compile
t = time.time(); out = play_many(seeds, AGENTS[agent], depth, TABS, H, W, TUPLES, 10**7); dt = time.time() - t
res = dict(label=label, agent=agent, depth=depth, weights=extra, seeds=[s0, s0 + n], threads=threads, wall_sec=round(dt, 1),
           ms_per_move_core=dt * threads / out[:, 2].sum() * 1000,
           score=out[:, 0].tolist(), maxrank=out[:, 1].astype(int).tolist(), moves=out[:, 2].astype(int).tolist())
json.dump(res, open(f'results/games_{label}.json', 'w'))
print(label, 'games', n, 'wall', round(dt, 1), 's', 'mean score', round(out[:, 0].mean()), '2048 rate', (out[:, 1] >= 11).mean(),
      'ms/move', round(res['ms_per_move_core'], 4), flush=True)
