"""Our nneonneo-exact expectimax plays; at every move nneonneo/2048-ai is also asked, and disagreements are logged.
Same seed + same moves = same game, so this checks agreement on every position the agent actually reaches.
Usage: XIAO_LIB=/path/to/2048-ai/bin/2048.so python3 code/match_xiao.py <label> <first_seed> <n_games> [processes] [max_moves]"""
import numpy as np, sys, os, json, time, ctypes
from multiprocessing import Pool
from g2048 import XMOVE, HEUR32, x_score_moves, new_tt, max_rank
from run_xiao import load_lib, start, step, TABS

MAX_LOGGED = 50  # disagreements kept per game
MAX_MOVES = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9  # cap only for quick checks


def best_of(scores):
    """find_best_move: strict > from best = 0, moves in order 0..3; -1 if no legal move."""
    best, bd = 0.0, -1
    for d in range(4):
        if scores[d] > best:
            best, bd = scores[d], d
    return bd


def play(seed):
    devnull = os.open(os.devnull, os.O_WRONLY); os.dup2(devnull, 1)  # his library prints on every call
    lib = load_lib()
    lib.score_toplevel_move.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.score_toplevel_move.restype = ctypes.c_float
    tt = new_tt(); cnt = np.zeros(3, np.int64); out = np.zeros(4, np.float32); stamp = 0
    b = np.uint64(start(seed)); score = 0.0; moves = 0; t_ours = t_his = 0.0; disagree = []; n_dis = 0
    while True:
        t = time.perf_counter(); stamp = x_score_moves(b, XMOVE, HEUR32, tt, stamp, cnt, out); t_ours += time.perf_counter() - t
        ours = out.copy(); d = best_of(ours)
        t = time.perf_counter(); his = [lib.score_toplevel_move(int(b), m) for m in range(4)]; t_his += time.perf_counter() - t
        h = best_of(his)
        if d != h:
            n_dis += 1
            if len(disagree) < MAX_LOGGED:
                disagree.append(dict(move=moves, board=hex(int(b)), ours=d, his=h,
                                     ours_scores=[float(x) for x in ours], his_scores=[float(x) for x in his]))
        if d < 0 or moves >= MAX_MOVES:
            break
        b, r = step(b, d, TABS); b = np.uint64(b); score += r; moves += 1
    print(f'seed {seed} score {score:.0f} maxtile {2 ** int(max_rank(b))} moves {moves} disagreements {n_dis}',
          file=sys.stderr, flush=True)
    return dict(seed=seed, score=score, maxrank=int(max_rank(b)), moves=moves, n_disagree=n_dis, disagreements=disagree,
                ms_ours=1000 * t_ours / max(moves, 1), ms_his=1000 * t_his / max(moves, 1))


if __name__ == '__main__':
    label, s0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    t = time.time()
    with Pool(procs) as p:
        games = p.map(play, range(s0, s0 + n), chunksize=1)
    dt = time.time() - t
    positions = sum(g['moves'] + 1 for g in games); dis = sum(g['n_disagree'] for g in games)
    res = dict(label=label, agent='xiao_match', seeds=[s0, s0 + n], processes=procs, wall_sec=round(dt, 1),
               positions=positions, disagreements=dis, agreement=1 - dis / positions,
               games_with_disagreement=sum(g['n_disagree'] > 0 for g in games),
               score=[g['score'] for g in games], maxrank=[g['maxrank'] for g in games], moves=[g['moves'] for g in games],
               ms_per_move_core=float(np.mean([g['ms_ours'] for g in games])), games=games)
    json.dump(res, open(f'results/games_{label}.json', 'w'))
    print(f'{label}: {n} games, agreement {100 * res["agreement"]:.4f}% over {positions} positions, '
          f'{res["games_with_disagreement"]} games with a disagreement, mean score {np.mean(res["score"]):.0f}', file=sys.stderr)
