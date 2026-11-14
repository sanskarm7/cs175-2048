"""2048 on an N x N board (N = 3..8). Slower than g2048.py (array board instead of one 64-bit int),
but works for any size. Cells hold log2 of the tile (0 = empty). Moves: 0 up, 1 down, 2 left, 3 right.

Agents: 0 random, 1 greedy, 2 corner, 3 flat Monte Carlo (param = rollouts per move),
10 expectimax + hand formula (param = depth), 11 expectimax + learned line table (param = depth).
The hand formula is nneonneo's per-line formula (as in g2048.py) applied to every row and column.
The learned table scores each row/column (under all 8 symmetries) with one table per distance from the edge;
it is a simple size-general stand-in for the 4x6-tuple network.
"""
import numpy as np
from numba import njit, prange

MAXV = 16  # line-table alphabet: tiles above 2**15 share one code


@njit(cache=True)
def slide_line(line, n):
    """Slide/merge toward index 0 in place; return points scored and whether anything moved."""
    out = np.zeros(n, np.int8)
    k = 0; pts = 0.0; last = 0
    for i in range(n):
        v = line[i]
        if v == 0:
            continue
        if last != 0 and v == last:
            out[k - 1] = v + 1; pts += 2.0 ** (v + 1); last = 0
        else:
            out[k] = v; k += 1; last = v
    moved = False
    for i in range(n):
        if out[i] != line[i]:
            moved = True
        line[i] = out[i]
    return pts, moved


@njit(cache=True)
def do_move(b, d, n):
    """b: (n, n) int8. Returns (new board, points, moved)."""
    nb = b.copy()
    line = np.empty(n, np.int8)
    pts = 0.0; moved = False
    for k in range(n):
        for i in range(n):
            if d == 0: line[i] = nb[i, k]
            elif d == 1: line[i] = nb[n - 1 - i, k]
            elif d == 2: line[i] = nb[k, i]
            else: line[i] = nb[k, n - 1 - i]
        p, m = slide_line(line, n)
        pts += p; moved = moved or m
        for i in range(n):
            if d == 0: nb[i, k] = line[i]
            elif d == 1: nb[n - 1 - i, k] = line[i]
            elif d == 2: nb[k, i] = line[i]
            else: nb[k, n - 1 - i] = line[i]
    return nb, pts, moved


@njit(cache=True)
def spawn(b, n):
    cnt = 0
    for i in range(n):
        for j in range(n):
            if b[i, j] == 0: cnt += 1
    if cnt == 0:
        return
    k = np.random.randint(cnt)
    v = 1 if np.random.random() < 0.9 else 2
    for i in range(n):
        for j in range(n):
            if b[i, j] == 0:
                if k == 0:
                    b[i, j] = v; return
                k -= 1


@njit(cache=True)
def line_heur(b, n, horizontal, k):
    s = 0.0; empty = 0; merges = 0; prev = 0; counter = 0; ml = 0.0; mr = 0.0; last = 0
    for i in range(n):
        r = b[k, i] if horizontal else b[i, k]
        s += r ** 3.5
        if r == 0:
            empty += 1
        else:
            if prev == r: counter += 1
            elif counter > 0:
                merges += 1 + counter; counter = 0
            prev = r
        if i > 0:
            if last > r: ml += last ** 4.0 - r ** 4.0
            else: mr += r ** 4.0 - last ** 4.0
        last = r
    if counter > 0: merges += 1 + counter
    return 200000.0 + 270.0 * empty + 700.0 * merges - 47.0 * min(ml, mr) - 11.0 * s


@njit(cache=True)
def heur_eval(b, n):
    t = 0.0
    for k in range(n):
        t += line_heur(b, n, True, k) + line_heur(b, n, False, k)
    return t


@njit(cache=True)
def sym_cell(b, n, s, i, j):
    """Cell (i, j) of the board under symmetry s (0..7)."""
    if s >= 4: j = n - 1 - j
    r = s % 4
    if r == 0: return b[i, j]
    if r == 1: return b[j, n - 1 - i]
    if r == 2: return b[n - 1 - i, n - 1 - j]
    return b[n - 1 - j, i]


@njit(cache=True)
def nt_index(b, n, s, row):
    idx = 0
    for j in range(n):
        v = sym_cell(b, n, s, row, j)
        if v >= MAXV: v = MAXV - 1
        idx = idx * MAXV + v
    return idx


@njit(cache=True)
def nt_eval(b, n, W):
    t = 0.0
    for s in range(8):
        for row in range(n):
            t += W[min(row, n - 1 - row), nt_index(b, n, s, row)]
    return t


@njit(cache=True)
def nt_update(b, n, W, delta):
    d = delta / (8 * n); t = 0.0
    for s in range(8):
        for row in range(n):
            c = min(row, n - 1 - row); k = nt_index(b, n, s, row)
            W[c, k] += d; t += W[c, k]
    return t


def new_weights(n):
    return np.zeros(((n + 1) // 2, MAXV ** n), np.float32)


@njit(cache=True)
def chance_node(after, n, depth, prob, kind, W):
    if depth == 0 or prob < 1e-4:
        return heur_eval(after, n) if kind == 0 else nt_eval(after, n, W)
    cnt = 0
    for i in range(n):
        for j in range(n):
            if after[i, j] == 0: cnt += 1
    tot = 0.0
    for i in range(n):
        for j in range(n):
            if after[i, j] != 0: continue
            for v in (1, 2):
                p = 0.9 if v == 1 else 0.1
                after[i, j] = v
                best = 0.0
                for d in range(4):
                    nb, r, m = do_move(after, d, n)
                    if m:
                        val = chance_node(nb, n, depth - 1, prob * p / cnt, kind, W)
                        if kind == 1: val += r
                        if val > best: best = val
                tot += p * best
            after[i, j] = 0
    return tot / cnt


@njit(cache=True)
def random_move(b, n):
    legal = np.empty(4, np.int64); c = 0
    for d in range(4):
        nb, r, m = do_move(b, d, n)
        if m: legal[c] = d; c += 1
    return -1 if c == 0 else legal[np.random.randint(c)]


@njit(cache=True)
def choose(b, n, agent, param, W):
    best_d = -1; best = -1e30
    if agent == 0:
        return random_move(b, n)
    for d in (1, 2, 3, 0):
        nb, r, m = do_move(b, d, n)
        if not m: continue
        if agent == 2: return d
        if agent == 1: val = r
        elif agent == 3:
            tot = 0.0
            for k in range(param):
                s = nb.copy(); spawn(s, n); sc = r
                while True:
                    a = random_move(s, n)
                    if a < 0: break
                    s, r2, m2 = do_move(s, a, n); sc += r2; spawn(s, n)
                tot += sc
            val = tot / param
        else:
            val = chance_node(nb, n, param - 1, 1.0, agent - 10, W)
            if agent == 11: val += r
        if val > best: best = val; best_d = d
    return best_d


@njit(cache=True)
def play_one(seed, n, agent, param, W, max_moves):
    np.random.seed(seed)
    b = np.zeros((n, n), np.int8); spawn(b, n); spawn(b, n)
    score = 0.0; moves = 0
    while moves < max_moves:
        d = choose(b, n, agent, param, W)
        if d < 0: break
        b, r, m = do_move(b, d, n); score += r; spawn(b, n); moves += 1
    return score, b.max(), moves


@njit(cache=True, parallel=True)
def play_many(seeds, n, agent, param, W, max_moves):
    out = np.zeros((seeds.shape[0], 3))
    for i in prange(seeds.shape[0]):
        s, m, mv = play_one(seeds[i], n, agent, param, W, max_moves)
        out[i, 0] = s; out[i, 1] = m; out[i, 2] = mv
    return out


@njit(cache=True)
def td_train(n, n_games, seed0, alpha, W, max_moves):
    """Afterstate TD(0), backward update at episode end (as in g2048.td_train)."""
    path = np.zeros((max_moves, n, n), np.int8); rew = np.zeros(max_moves)
    log = np.zeros((n_games, 3))
    for g in range(n_games):
        np.random.seed(seed0 + g)
        b = np.zeros((n, n), np.int8); spawn(b, n); spawn(b, n)
        T = 0; score = 0.0
        while T < max_moves:
            best = -1e30; bd = -1; bnb = b.copy(); br = 0.0
            for d in range(4):
                nb, r, m = do_move(b, d, n)
                if m:
                    v = r + nt_eval(nb, n, W)
                    if v > best: best = v; bd = d; bnb = nb; br = r
            if bd < 0: break
            path[T] = bnb; rew[T] = br; T += 1; score += br
            b = bnb.copy(); spawn(b, n)
        target = 0.0
        for t in range(T - 1, -1, -1):
            err = target - nt_eval(path[t], n, W)
            target = rew[t] + nt_update(path[t], n, W, alpha * err)
        log[g, 0] = score; log[g, 1] = b.max(); log[g, 2] = T
    return log
