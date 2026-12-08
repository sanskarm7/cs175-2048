"""n-tuple network, version 2: the 4x6-tuple network plus optional
  - large-tile feature (Yeh et al. 2017, Sec. IV.A): one extra weight table indexed by the counts of
    2048/4096/8192/16384/32768 tiles on the board (each count capped at 7);
  - temporal coherence (TC) learning (Jaskowski 2018, Alg. 2): every weight i gets its own step size
    |E_i| / A_i (1 while A_i = 0), where E_i and A_i accumulate the TD errors and their absolute values;
  - lambda-returns: the backward end-of-game update uses G_t = r_{t+1} + (1 - lam) V(s'_{t+1}) + lam G_{t+1}
    (offline forward-view lambda-return; lam = 0 is the TD(0) update of g2048.td_train).
With mode 0 (plain TD), lam = 0 and no large-tile feature, td_train2 reproduces g2048.td_train exactly.
"""
import numpy as np
from numba import njit, prange
from g2048 import move, spawn, init_board, max_rank, count_empty, PAT_SIZE, N_PAT, WALL_BOARD

LT_SIZE = 8 ** 5  # counts of 2048..32768 tiles, each capped at 7, in base 8


def new_weights2():
    """W (pattern tables) and L (large-tile table), all zero."""
    return np.zeros((N_PAT, PAT_SIZE), np.float32), np.zeros(LT_SIZE, np.float32)


@njit(cache=True, inline='always')
def lt_index(b):
    """Index of the large-tile feature: counts of ranks 11..15 (2048..32768), each capped at 7, in base 8."""
    c = np.zeros(5, np.int64)
    for i in range(16):
        v = int((b >> np.uint64(4 * i)) & np.uint64(0xF))
        if v >= 11:
            c[v - 11] += 1
    idx = 0
    for j in range(4, -1, -1):
        idx = idx * 8 + min(c[j], 7)
    return idx


@njit(cache=True)
def eval2(b, W, L, use_lt, TUPLES):
    cells = np.empty(16, np.int64)
    for i in range(16):
        cells[i] = (b >> np.uint64(4 * i)) & np.uint64(0xF)
    s = 0.0
    for j in range(TUPLES.shape[0]):
        k = 0
        for c in range(TUPLES.shape[1]):
            k = k * 16 + cells[TUPLES[j, c]]
        s += W[j // 8, k]
    if use_lt:
        s += L[lt_index(b)]
    return s


@njit(cache=True)
def update2(b, err, mode, alpha, beta, W, L, E, A, EL, AL, use_lt, TUPLES):
    """Apply one update for afterstate b with TD error err; return the new value V(b).
    mode 0: plain TD, every touched weight += alpha * err / m.
    mode 1: TC, every touched weight += beta * (|E_i| / A_i) * err / m, then E_i += err, A_i += |err|.
    m = number of weights touched (32, or 33 with the large-tile feature)."""
    cells = np.empty(16, np.int64)
    for i in range(16):
        cells[i] = (b >> np.uint64(4 * i)) & np.uint64(0xF)
    m = TUPLES.shape[0] + (1 if use_lt else 0)
    s = 0.0
    if mode == 0:
        d = (alpha * err) / m
        for j in range(TUPLES.shape[0]):
            k = 0
            for c in range(TUPLES.shape[1]):
                k = k * 16 + cells[TUPLES[j, c]]
            W[j // 8, k] += d
            s += W[j // 8, k]
        if use_lt:
            q = lt_index(b)
            L[q] += d
            s += L[q]
    else:
        ae = abs(err)
        for j in range(TUPLES.shape[0]):
            k = 0
            for c in range(TUPLES.shape[1]):
                k = k * 16 + cells[TUPLES[j, c]]
            p = j // 8
            a = abs(E[p, k]) / A[p, k] if A[p, k] != 0.0 else 1.0
            W[p, k] += beta * a * err / m
            E[p, k] += err
            A[p, k] += ae
            s += W[p, k]
        if use_lt:
            q = lt_index(b)
            a = abs(EL[q]) / AL[q] if AL[q] != 0.0 else 1.0
            L[q] += beta * a * err / m
            EL[q] += err
            AL[q] += ae
            s += L[q]
    return s


@njit(cache=True)
def td_train2(n_games, seed0, mode, alpha, beta, lam, use_lt, W, L, E, A, EL, AL, TUPLES, tabs, log_every):
    """Self-play with greedy afterstate selection; backward update at game end with lambda-returns.
    Returns per-block (mean score, 2048 rate, mean moves)."""
    LEFT, RIGHT, SCORE = tabs
    nblk = n_games // log_every
    log = np.zeros((nblk, 3), np.float64)
    path_b = np.empty(200000, np.uint64)
    path_r = np.empty(200000, np.float64)
    for g in range(n_games):
        np.random.seed(seed0 + g)
        b = init_board()
        T = 0
        score = 0.0
        while True:
            best_d = -1; best = -1e30; best_nb = b; best_r = 0.0
            for d in range(4):
                nb, r = move(b, d, LEFT, RIGHT, SCORE)
                if nb != b:
                    v = r + eval2(nb, W, L, use_lt, TUPLES)
                    if v > best:
                        best = v; best_d = d; best_nb = nb; best_r = r
            if best_d < 0:
                break
            path_b[T] = best_nb; path_r[T] = best_r; T += 1
            score += best_r
            b = spawn(best_nb)
        # backward pass: target(t) = lambda-return of afterstate t; terminal target 0
        target = 0.0
        for t in range(T - 1, -1, -1):
            err = target - eval2(path_b[t], W, L, use_lt, TUPLES)
            vnew = update2(path_b[t], err, mode, alpha, beta, W, L, E, A, EL, AL, use_lt, TUPLES)
            target = path_r[t] + (1.0 - lam) * vnew + lam * target
        k = g // log_every
        if k < nblk:
            log[k, 0] += score / log_every
            log[k, 1] += (1.0 if max_rank(b) >= 11 else 0.0) / log_every
            log[k, 2] += T / log_every
    return log


@njit(cache=True)
def _cum_error(deltas, j, upto, lam):
    """Delta_j = sum_{k=0}^{upto} lam^k * deltas[j + k] (Jaskowski 2018, Alg. 3 line 4)."""
    tot = 0.0; w = 1.0
    for k in range(upto + 1):
        tot += w * deltas[j + k]
        w *= lam
    return tot


@njit(cache=True)
def td_train_delayed(n_games, seed0, mode, alpha, beta, lam, h, use_lt, W, L, E, A, EL, AL, TUPLES, tabs, log_every):
    """Online delayed-TD/TC(lambda) on the compiled board layout (see td_train_delayed_multi)."""
    starts = np.zeros(1, np.uint64); starts[0] = WALL_BOARD
    return td_train_delayed_multi(n_games, seed0, starts, mode, alpha, beta, lam, h, use_lt, W, L, E, A, EL, AL, TUPLES, tabs, log_every)


@njit(cache=True)
def td_train_delayed_multi(n_games, seed0, starts, mode, alpha, beta, lam, h, use_lt, W, L, E, A, EL, AL, TUPLES, tabs, log_every):
    """Online delayed-TD(lambda) / delayed-TC(lambda) of Jaskowski 2018 (Alg. 3 and 4).
    After every move the TD error of the previous afterstate is computed with the current weights,
    delta_j = r_{j+1} + V(s'_{j+1}) - V(s'_j) (terminal: delta = -V(s'_last)). Afterstate j is updated once, when it is h
    moves old, with the cumulative error Delta_j = sum_{k=0}^{h} lam^k delta_{j+k}; at game end the last h afterstates are
    flushed with the errors available (Alg. 3, FINALLY). In TC mode E and A accumulate Delta (Alg. 4).
    Game g starts from the wall board starts[(seed0 + g) % len(starts)] plus two spawned tiles, so one network can
    train on several wall layouts (wall rules must be on: WALLS set, e.g. WALLS=- for no fixed wall)."""
    LEFT, RIGHT, SCORE = tabs
    nblk = n_games // log_every
    log = np.zeros((nblk, 3), np.float64)
    path_b = np.empty(200000, np.uint64)
    deltas = np.empty(200000, np.float64)
    for g in range(n_games):
        np.random.seed(seed0 + g)
        b = spawn(spawn(starts[(seed0 + g) % starts.shape[0]]))  # one start board: identical to init_board()
        T = 0
        score = 0.0
        while True:
            best_d = -1; best = -1e30; best_nb = b; best_r = 0.0
            for d in range(4):
                nb, r = move(b, d, LEFT, RIGHT, SCORE)
                if nb != b:
                    v = r + eval2(nb, W, L, use_lt, TUPLES)
                    if v > best:
                        best = v; best_d = d; best_nb = nb; best_r = r
            if best_d < 0:
                break
            if T > 0:  # TD error of the previous afterstate, with the current weights
                deltas[T - 1] = best_r + eval2(best_nb, W, L, use_lt, TUPLES) - eval2(path_b[T - 1], W, L, use_lt, TUPLES)
                j = T - 1 - h
                if j >= 0:
                    update2(path_b[j], _cum_error(deltas, j, h, lam), mode, alpha, beta, W, L, E, A, EL, AL, use_lt, TUPLES)
            path_b[T] = best_nb; T += 1
            score += best_r
            b = spawn(best_nb)
        if T > 0:
            deltas[T - 1] = -eval2(path_b[T - 1], W, L, use_lt, TUPLES)  # terminal afterstate: target 0
            # (if the game is long enough) the afterstate that just became h moves old
            j = T - 1 - h
            if j >= 0:
                update2(path_b[j], _cum_error(deltas, j, h, lam), mode, alpha, beta, W, L, E, A, EL, AL, use_lt, TUPLES)
            # FINALLY: flush the most recent afterstates with the errors that exist
            for j in range(max(0, T - h), T):
                update2(path_b[j], _cum_error(deltas, j, T - 1 - j, lam), mode, alpha, beta, W, L, E, A, EL, AL, use_lt, TUPLES)
        k = g // log_every
        if k < nblk:
            log[k, 0] += score / log_every
            log[k, 1] += (1.0 if max_rank(b) >= 11 else 0.0) / log_every
            log[k, 2] += T / log_every
    return log


# ---------------------------------------------------------------- play (greedy d1 or expectimax d2+)

@njit(cache=False)
def chance2(after, depth, prob, W, L, use_lt, TUPLES, tabs):
    """Value of an afterstate (TD style: future reward + learned value), as g2048.chance_node with kind 1."""
    LEFT, RIGHT, SCORE = tabs
    if depth == 0 or prob < 1e-4:
        return eval2(after, W, L, use_lt, TUPLES)
    n = count_empty(after)
    tot = 0.0
    for i in range(16):
        if (after >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            for j in range(2):
                p = 0.9 if j == 0 else 0.1
                s = after | (np.uint64(j + 1) << np.uint64(4 * i))
                best = 0.0
                for d in range(4):
                    nb, r = move(s, d, LEFT, RIGHT, SCORE)
                    if nb != s:
                        val = chance2(nb, depth - 1, prob * p / n, W, L, use_lt, TUPLES, tabs) + r
                        if val > best:
                            best = val
                tot += p * best
    return tot / n


@njit(cache=False)
def best_move2(b, depth, W, L, use_lt, TUPLES, tabs):
    LEFT, RIGHT, SCORE = tabs
    best_d = -1; best = -1e30
    for d in range(4):
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        if nb != b:
            val = chance2(nb, depth - 1, 1.0, W, L, use_lt, TUPLES, tabs) + r
            if val > best:
                best = val; best_d = d
    return best_d


@njit(cache=False)
def play_one2(seed, depth, W, L, use_lt, TUPLES, tabs, max_moves):
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board()
    score = 0.0; moves = 0
    while moves < max_moves:
        d = best_move2(b, depth, W, L, use_lt, TUPLES, tabs)
        if d < 0:
            break
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        score += r
        b = spawn(nb)
        moves += 1
    return score, max_rank(b), moves


@njit(cache=False, parallel=True)
def play_many2(seeds, depth, W, L, use_lt, TUPLES, tabs, max_moves):
    out = np.zeros((seeds.shape[0], 3), np.float64)
    for i in prange(seeds.shape[0]):
        s, m, mv = play_one2(seeds[i], depth, W, L, use_lt, TUPLES, tabs, max_moves)
        out[i, 0] = s; out[i, 1] = m; out[i, 2] = mv
    return out
