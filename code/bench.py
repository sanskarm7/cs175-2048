"""Timing: games/sec and ms/move for each agent (4 threads via numba prange), plus TD training speed."""
import numpy as np, time, json, sys
from g2048 import *
import numba
numba.set_num_threads(4)
DUMMY = np.zeros((4, 1), np.float32)
res = {}
def run(name, agent, depth, n, W=DUMMY):
    seeds = np.arange(10**6, 10**6 + n, dtype=np.int64)
    play_many(seeds[:2], agent, depth, TABS, HEUR, W, TUPLES, 10)  # compile
    t = time.time(); out = play_many(seeds, agent, depth, TABS, HEUR, W, TUPLES, 10**6); dt = time.time() - t
    mv = out[:, 2].sum()
    r = dict(games=n, sec=round(dt, 2), sec_per_game_4cores=round(dt / n, 4),
             ms_per_move_1core=round(dt * 4 / mv * 1000, 4), mean_moves=round(mv / n), mean_score=round(out[:, 0].mean()),
             rate2048=float((out[:, 1] >= 11).mean()))
    res[name] = r; print(name, r, flush=True)
run('random', 0, 0, 20000)
run('greedy', 1, 0, 20000)
run('corner', 2, 0, 20000)
run('heur_d1', 10, 1, 2000)
run('heur_d2', 10, 2, 200)
run('heur_d3', 10, 3, 20)
W = new_weights()
t = time.time(); td_train(10, 1, 0.1, W, TUPLES, TABS, 10); 
t = time.time(); log = td_train(2000, 1, 0.1, W, TUPLES, TABS, 1000); dt = time.time() - t
res['td_train_2000_games'] = dict(sec=round(dt, 1), moves_per_sec=round(log[:, 2].sum() * 1000 / dt), log=log.tolist())
print(res['td_train_2000_games'])
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else 'bench.json', 'w'), indent=1)
