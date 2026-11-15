"""Play nneonneo/Xiao's expectimax (github.com/nneonneo/2048-ai, MIT license, built separately) on our engine and seeds.
Our engine spawns tiles from the seed exactly as in play_one; his library only picks the move.
Usage: XIAO_LIB=/path/to/2048-ai/bin/2048.so python3 code/run_xiao.py <label> <first_seed> <n_games> [processes]"""
import numpy as np, sys, os, json, time, ctypes
from multiprocessing import Pool
from numba import njit
from g2048 import TABS, move, spawn, init_board, max_rank

LIB = os.environ.get('XIAO_LIB', os.path.expanduser('~/code/nneonneo-2048-ai/bin/2048.so'))


@njit(cache=True)
def start(seed):
    np.random.seed(seed)
    return init_board()


@njit(cache=True)
def step(b, d, tabs):
    nb, r = move(b, d, tabs[0], tabs[1], tabs[2])
    return spawn(nb), r


def load_lib():
    lib = ctypes.CDLL(LIB)
    lib.init_tables()
    lib.find_best_move.argtypes = [ctypes.c_uint64]
    lib.find_best_move.restype = ctypes.c_int
    lib.execute_move.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.execute_move.restype = ctypes.c_uint64
    return lib


def play(seed):
    # his find_best_move prints on every move: silence C stdout in this worker
    devnull = os.open(os.devnull, os.O_WRONLY); os.dup2(devnull, 1)
    lib = load_lib()
    # keep the board np.uint64 across Python calls: a plain int is typed int64 by numba and int64 >> uint64 goes through
    # float64, which corrupts boards above 2**53
    b = np.uint64(start(seed)); score = 0.0; moves = 0; think = 0.0
    while True:
        t = time.perf_counter(); d = lib.find_best_move(int(b)); think += time.perf_counter() - t
        if d < 0:
            break
        b, r = step(b, d, TABS); b = np.uint64(b); score += r; moves += 1
    print(f'seed {seed} score {score:.0f} maxtile {2 ** int(max_rank(b))} moves {moves}', file=sys.stderr, flush=True)
    return score, int(max_rank(b)), moves, think


if __name__ == '__main__':
    label, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    seeds = list(range(s0, s0 + n))
    t = time.time()
    with Pool(procs) as p:
        out = p.map(play, seeds, chunksize=1)
    dt = time.time() - t
    sc, mr, mv, th = (list(x) for x in zip(*out))
    res = dict(label=label, agent='xiao', lib=LIB, seeds=[s0, s0 + n], threads=procs, wall_sec=round(dt, 1),
               ms_per_move_core=sum(th) / sum(mv) * 1000, score=sc, maxrank=mr, moves=mv)
    json.dump(res, open(f'results/games_{label}.json', 'w'))
    print(label, 'games', n, 'wall', round(dt, 1), 's', 'mean score', round(np.mean(sc)), '2048 rate', np.mean(np.array(mr) >= 11),
          'ms/move', round(res['ms_per_move_core'], 2), file=sys.stderr, flush=True)
