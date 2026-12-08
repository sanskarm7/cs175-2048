"""Clean single-core timing of every agent in the final comparison (run with nothing else on the machine).
Normal 4x4 board, tuning seeds from 2,000,001. Reports ms per move, moves per game and seconds per game, plus the
training speed of the J1 recipe. Writes results/timing_final.json.
Usage: python3 code/timing2.py <weights_dir>"""
import numpy as np, sys, os, time, json, platform, numba
from g2048 import TABS, TUPLES, HEUR, XMOVE, play_many, play_one_x
from ntuple2 import play_many2, td_train_delayed
from mcts import play_many_mcts

numba.set_num_threads(1)
wd = sys.argv[1]
z = np.load(os.path.join(wd, 'j1_r0.npz')); W, L = z['W'], z['L']
D = np.zeros((4, 1), np.float32)
S0 = 2_000_001
res = {}


def timed(name, fn, n, note=''):
    seeds = np.arange(S0, S0 + n, dtype=np.int64)
    fn(seeds[:1], 3)  # compile
    t = time.time(); out = fn(seeds, 10 ** 7); dt = time.time() - t
    mv = float(out[:, 2].sum())
    res[name] = dict(games=n, ms_per_move=dt / mv * 1000, moves_per_game=mv / n, sec_per_game=dt / n, note=note)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items()}, flush=True)


timed('random', lambda s, m: play_many(s, 0, 0, TABS, HEUR, D, TUPLES, m), 500)
timed('greedy', lambda s, m: play_many(s, 1, 0, TABS, HEUR, D, TUPLES, m), 500)
timed('flat MC, 200 rollouts per move', lambda s, m: play_many(s, 3, 200, TABS, HEUR, D, TUPLES, m), 3)
timed('MCTS, 400 simulations', lambda s, m: play_many_mcts(s, 400, 1.0, 2, TABS, m), 3)
timed('heuristic expectimax, depth 2', lambda s, m: play_many(s, 10, 2, TABS, HEUR, D, TUPLES, m), 50)
timed('heuristic expectimax, depth 3', lambda s, m: play_many(s, 10, 3, TABS, HEUR, D, TUPLES, m), 5)
timed('n-tuple J1, greedy', lambda s, m: play_many2(s, 1, W, L, 0, TUPLES, TABS, m), 20)
timed('n-tuple J1, depth 2', lambda s, m: play_many2(s, 2, W, L, 0, TUPLES, TABS, m), 3)
timed('n-tuple J1, depth 3', lambda s, m: play_many2(s, 3, W, L, 0, TUPLES, TABS, m), 1)

# nneonneo-exact: one full game (its cost per move grows as the board fills, so a partial game would understate it)
play_one_x(S0, TABS, XMOVE, 3)
t = time.time(); s, mr, mv, leaves, hits = play_one_x(S0, TABS, XMOVE, 10 ** 7); dt = time.time() - t
res['nneonneo expectimax'] = dict(games=1, ms_per_move=dt / mv * 1000, moves_per_game=float(mv), sec_per_game=dt, note='one full game')
print('nneonneo expectimax', res['nneonneo expectimax'], flush=True)

# training speed of the J1 recipe, starting from trained weights so games have their full length
W2, L2 = W.copy(), L.copy(); E, A = np.zeros_like(W2), np.zeros_like(W2); d1 = np.zeros(1, np.float32)
td_train_delayed(2, 9_900_000, 1, 0.0, 1.0, 0.5, 3, 0, W2, L2, E, A, d1, d1, TUPLES, TABS, 1)
t = time.time(); log = td_train_delayed(100, 9_900_100, 1, 0.0, 1.0, 0.5, 3, 0, W2, L2, E, A, d1, d1, TUPLES, TABS, 100); dt = time.time() - t
res['J1 training'] = dict(games=100, moves_per_sec=log[0, 2] * 100 / dt, sec=dt)
print('J1 training', res['J1 training'], flush=True)

res['machine'] = dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(), python=platform.python_version(),
                      numba=numba.__version__, threads=1)
json.dump(res, open('results/timing_final.json', 'w'), indent=1)
