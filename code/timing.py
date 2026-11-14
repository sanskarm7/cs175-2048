"""Clean single-core timing (run with nothing else on the machine). ms per move and games per hour per core."""
import numpy as np, time, json, numba
from g2048 import *
numba.set_num_threads(1)
D = np.zeros((4, 1), np.float32); W = np.load('W_main.npy'); Ht = build_heur_table(json.load(open('results/t2_hill_best_weights.json')))
plan = [('random', 0, 0, D, HEUR, 2000), ('greedy', 1, 0, D, HEUR, 2000), ('corner', 2, 0, D, HEUR, 2000),
        ('mc_r50', 3, 50, D, HEUR, 4), ('heur_d1', 10, 1, D, HEUR, 2000), ('heur_d2', 10, 2, D, HEUR, 100),
        ('heur_d2_tuned', 10, 2, D, Ht, 100), ('heur_d3', 10, 3, D, HEUR, 10), ('heur_d4', 10, 4, D, HEUR, 2),
        ('ntuple_d1', 11, 1, W, HEUR, 200), ('ntuple_d2', 11, 2, W, HEUR, 20), ('ntuple_d3', 11, 3, W, HEUR, 3)]
res = {}
for name, a, d, w, h, n in plan:
    seeds = np.arange(1, n + 1, dtype=np.int64)
    play_many(seeds[:1], a, d, TABS, h, w, TUPLES, 3)
    t = time.time(); out = play_many(seeds, a, d, TABS, h, w, TUPLES, 10**7); dt = time.time() - t
    mv = out[:, 2].sum()
    res[name] = dict(games=n, ms_per_move=dt / mv * 1000, sec_per_game=dt / n, mean_moves=mv / n, boards_scored_per_move=out[:, 3].sum() / mv)
    print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
W2 = W.copy(); td_train(5, 99, 0.4, W2, TUPLES, TABS, 5)
t = time.time(); log = td_train(1000, 20_000_000, 0.4, W2, TUPLES, TABS, 1000); dt = time.time() - t
res['td_train'] = dict(games=1000, sec=dt, moves_per_sec=log[0, 2] * 1000 / dt, sec_per_game=dt / 1000)
print('td_train', res['td_train'])
import platform, os
res['machine'] = dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(), python=platform.python_version(), numba=numba.__version__)
json.dump(res, open('results/timing_clean.json', 'w'), indent=1)
