"""Check that agent 12 (our nneonneo-exact expectimax) matches nneonneo/2048-ai move for move.
Boards come from heuristic-expectimax games on tuning seeds; both engines score all four moves on each board.
Usage: XIAO_LIB=/path/to/2048-ai/bin/2048.so python3 code/test_xiao.py [n_games] [every_kth_move]"""
import numpy as np, sys, os, time, ctypes
from numba import njit
from g2048 import TABS, HEUR, HEUR32, move, spawn, init_board, expectimax_move, x_score_moves, new_tt, TUPLES, count_distinct
from run_xiao import load_lib

n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 10
every = int(sys.argv[2]) if len(sys.argv) > 2 else 25


@njit(cache=True)
def collect(seed, every, tabs, HEUR, W, TUPLES):
    """Play heuristic expectimax depth 3 and keep every k-th board."""
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board(); out = np.zeros(20000, np.uint64); n = 0; t = 0; cnt = np.zeros(3, np.int64)
    while True:
        d = expectimax_move(b, 3, 0, tabs, HEUR, W, TUPLES, cnt)
        if d < 0:
            break
        if t % every == 0 and n < out.shape[0]:
            out[n] = b; n += 1
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        b = spawn(nb); t += 1
    return out[:n]


W = np.zeros((4, 1), np.float32)
boards = np.concatenate([collect(2_100_000 + g, every, TABS, HEUR, W, TUPLES) for g in range(n_games)])
print(f'{len(boards)} boards from {n_games} games', flush=True)

lib = load_lib()
lib.score_toplevel_move.argtypes = [ctypes.c_uint64, ctypes.c_int]
lib.score_toplevel_move.restype = ctypes.c_float
devnull = os.open(os.devnull, os.O_WRONLY); saved = os.dup(1)
libc = ctypes.CDLL(None)  # to flush his C stdout buffer before un-muting

tk, tv, td, ts = new_tt(); cnt = np.zeros(3, np.int64); out = np.zeros(4, np.float32); stamp = 0
x_score_moves(boards[0], TABS, HEUR32, tk, tv, td, ts, stamp, cnt, out)  # compile
agree = 0; rel = []; t_his = t_ours = 0.0; worst = []
for b in boards:
    os.dup2(devnull, 1)
    t = time.perf_counter(); his = np.array([lib.score_toplevel_move(int(b), m) for m in range(4)], np.float32); t_his += time.perf_counter() - t
    libc.fflush(None); os.dup2(saved, 1)
    t = time.perf_counter(); stamp = x_score_moves(b, TABS, HEUR32, tk, tv, td, ts, stamp, cnt, out); t_ours += time.perf_counter() - t
    ours = out.copy()
    # find_best_move: strict > from best = 0, moves in order 0..3
    hb = -1 if his.max() <= 0 else int(np.argmax(his)); ob = -1 if ours.max() <= 0 else int(np.argmax(ours))
    agree += hb == ob
    m = his > 0
    rel.append(np.max(np.abs(ours[m] - his[m]) / his[m]) if m.any() else 0.0)
    if hb != ob:
        worst.append((int(b), count_distinct(b), his.tolist(), ours.tolist()))
rel = np.array(rel)
print(f'move agreement: {agree}/{len(boards)} = {100 * agree / len(boards):.2f}%')
print(f'relative score difference: median {np.median(rel):.2e}, 99th pct {np.percentile(rel, 99):.2e}, max {rel.max():.2e}')
print(f'time per board: his {1000 * t_his / len(boards):.1f} ms, ours {1000 * t_ours / len(boards):.1f} ms')
print(f'table not-stored events: {cnt[2]}')
for w in worst[:5]:
    print('disagree: board', hex(w[0]), 'distinct', w[1], 'his', [round(x) for x in w[2]], 'ours', [round(x) for x in w[3]])
