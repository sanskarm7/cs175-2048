"""Fast 2048 engine + agents (numba).

Board = one 64-bit int, 4 bits per cell (Xiao's trick). Cell value v means tile 2**v (0 = empty).
Row r is bits 16r..16r+15; within a row, cell c is nibble c. Cells are numbered 0..15 row-major.
Moves: 0 up, 1 down, 2 left, 3 right.

Agents (all pick a move from the current board):
  random, greedy (max immediate score), corner (fixed preference order),
  expectimax with the hand heuristic (Xiao / nneonneo weights), expectimax with a learned n-tuple value.
Depth d = number of our own moves looked at, root included. d=1 is "pick the move whose resulting board scores best".
"""
import numpy as np
from numba import njit, prange
import math

import os
ROW_MASK = np.uint64(0xFFFF)
# Chance a new tile is a 2 (standard game: 0.9). Changing it is a rule-change test; numba freezes this at
# compile time, so use a separate NUMBA_CACHE_DIR when P2 is not 0.9.
P2 = float(os.environ.get('P2', '0.9'))
P4 = round(1.0 - P2, 10)
# General spawn mix: SPAWN="p2,p4,p8,p16" (chance a new tile is 2, 4, 8, 16). Overrides P2 when set.
_sp = os.environ.get('SPAWN')
SPAWN_P = np.array([float(x) for x in _sp.split(',')] if _sp else [P2, P4], np.float64)
SPAWN_P = SPAWN_P / SPAWN_P.sum()
SPAWN_CUM = np.cumsum(SPAWN_P)
N_SPAWN = SPAWN_P.shape[0]
# Walls: WALLS="0,5" puts a dead cell (code 15) at those cell indices (0..15, row-major). Tiles cannot move into,
# through or merge with a wall. Like P2, this is frozen at compile time: use a separate NUMBA_CACHE_DIR per layout.
# With walls on, the largest tile is capped at 16384 (code 14) because code 15 means wall.
# WALLS="-" turns the wall rules on with no fixed wall cell (boards may then carry walls placed per game, as in
# ntuple2.td_train_delayed_multi).
_wl = os.environ.get('WALLS', '').strip()
WALL_CELLS = [int(x) for x in _wl.split(',')] if _wl and _wl != '-' else []
HAS_WALLS = len(WALL_CELLS) > 0 or _wl == '-'
WALL_BOARD = np.uint64(sum(15 << (4 * c) for c in WALL_CELLS))

# ---------------------------------------------------------------- tables

CAP = 14 if HAS_WALLS else 15  # merges only between tiles below code CAP (walls on: 16384 is the largest tile)


def _segments(line):
    """Split a 4-cell line at walls (code 15, only when walls are on). Yields (segment, followed_by_wall)."""
    if not HAS_WALLS:
        yield line, False
        return
    seg = []
    for x in line:
        if x == 15:
            yield seg, True; seg = []
        else:
            seg.append(x)
    yield seg, False


def _build_tables(w=None):
    """Row move tables + per-row heuristic table. w = heuristic weights (dict)."""
    left = np.zeros(65536, np.uint16)
    right = np.zeros(65536, np.uint16)
    score = np.zeros(65536, np.float64)
    for r in range(65536):
        line = [(r >> (4 * i)) & 0xF for i in range(4)]
        # slide/merge toward index 0 (with walls: each wall-free segment slides on its own)
        out, s = [], 0
        for seg, wall in _segments(line):
            tiles = [x for x in seg if x]
            o, i = [], 0
            while i < len(tiles):
                if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < CAP:
                    o.append(tiles[i] + 1)
                    s += 1 << (tiles[i] + 1)
                    i += 2
                else:
                    o.append(tiles[i])
                    i += 1
            out += o + [0] * (len(seg) - len(o)) + ([15] if wall else [])
        left[r] = out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12)
        score[r] = s
        rev = line[::-1]
        rr = rev[0] | (rev[1] << 4) | (rev[2] << 8) | (rev[3] << 12)
        # right move of r = reverse(left move of reverse(r)); filled below
    for r in range(65536):
        line = [(r >> (4 * i)) & 0xF for i in range(4)]
        rr = line[3] | (line[2] << 4) | (line[1] << 8) | (line[0] << 12)
        lr = left[rr]
        ll = [(lr >> (4 * i)) & 0xF for i in range(4)]
        right[r] = ll[3] | (ll[2] << 4) | (ll[1] << 8) | (ll[0] << 12)
    return left, right, score


XIAO_W = dict(lost=200000.0, mono_pow=4.0, mono_w=47.0, sum_pow=3.5, sum_w=11.0, merge_w=700.0, empty_w=270.0)


def build_heur_table(w=XIAO_W):
    """nneonneo/2048-ai heuristic, per row (applied to rows and columns)."""
    h = np.zeros(65536, np.float64)
    for r in range(65536):
        line = [(r >> (4 * i)) & 0xF for i in range(4)]
        tot = w['lost']
        for seg, _ in _segments(line):  # with walls, score each wall-free segment on its own
            s = 0.0; empty = 0; merges = 0; prev = 0; counter = 0
            for rank in seg:
                s += rank ** w['sum_pow']
                if rank == 0:
                    empty += 1
                else:
                    if prev == rank:
                        counter += 1
                    elif counter > 0:
                        merges += 1 + counter; counter = 0
                    prev = rank
            if counter > 0:
                merges += 1 + counter
            ml = mr = 0.0
            for i in range(1, len(seg)):
                if seg[i - 1] > seg[i]:
                    ml += seg[i - 1] ** w['mono_pow'] - seg[i] ** w['mono_pow']
                else:
                    mr += seg[i] ** w['mono_pow'] - seg[i - 1] ** w['mono_pow']
            tot += w['empty_w'] * empty + w['merge_w'] * merges - w['mono_w'] * min(ml, mr) - w['sum_w'] * s
        h[r] = tot
    return h


LEFT, RIGHT, SCORE = _build_tables()
HEUR = build_heur_table()

# ---------------------------------------------------------------- board ops

@njit(cache=True, inline='always')
def transpose(x):
    a1 = x & np.uint64(0xF0F00F0FF0F00F0F)
    a2 = x & np.uint64(0x0000F0F00000F0F0)
    a3 = x & np.uint64(0x0F0F00000F0F0000)
    a = a1 | (a2 << np.uint64(12)) | (a3 >> np.uint64(12))
    b1 = a & np.uint64(0xFF00FF0000FF00FF)
    b2 = a & np.uint64(0x00FF00FF00000000)
    b3 = a & np.uint64(0x00000000FF00FF00)
    return b1 | (b2 >> np.uint64(24)) | (b3 << np.uint64(24))


@njit(cache=True)
def move(b, d, LEFT, RIGHT, SCORE):
    """Return (new_board, reward). d: 0 up,1 down,2 left,3 right."""
    t = transpose(b) if d < 2 else b
    tab = LEFT if (d == 0 or d == 2) else RIGHT
    out = np.uint64(0)
    rew = 0.0
    for r in range(4):
        sh = np.uint64(16 * r)
        row = (t >> sh) & np.uint64(0xFFFF)
        out |= np.uint64(tab[row]) << sh
        if d == 0 or d == 2:
            rew += SCORE[row]
        else:
            # score of a right move equals score of left move on the reversed row; reversal keeps merges
            rr = ((row & np.uint64(0xF)) << np.uint64(12)) | (((row >> np.uint64(4)) & np.uint64(0xF)) << np.uint64(8)) | \
                 (((row >> np.uint64(8)) & np.uint64(0xF)) << np.uint64(4)) | (row >> np.uint64(12))
            rew += SCORE[rr]
    if d < 2:
        out = transpose(out)
    return out, rew


@njit(cache=True, inline='always')
def count_empty(b):
    n = 0
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            n += 1
    return n


@njit(cache=True, inline='always')
def max_rank(b):
    m = 0
    for i in range(16):
        v = (b >> np.uint64(4 * i)) & np.uint64(0xF)
        if v > m and not (HAS_WALLS and v == 15):
            m = v
    return m


@njit(cache=True)
def spawn(b):
    """Put a 2 (prob P2, normally 90%) or 4 on a uniformly random empty cell."""
    n = count_empty(b)
    if n == 0:
        return b
    k = np.random.randint(n)
    u = np.random.random()
    j = 0
    while j < N_SPAWN - 1 and u >= SPAWN_CUM[j]:
        j += 1
    v = np.uint64(j + 1)
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            if k == 0:
                return b | (v << np.uint64(4 * i))
            k -= 1
    return b


@njit(cache=True)
def init_board():
    return spawn(spawn(WALL_BOARD))

# ---------------------------------------------------------------- evaluators

@njit(cache=True, inline='always')
def heur_eval(b, HEUR):
    t = transpose(b)
    s = 0.0
    for r in range(4):
        sh = np.uint64(16 * r)
        s += HEUR[(b >> sh) & np.uint64(0xFFFF)] + HEUR[(t >> sh) & np.uint64(0xFFFF)]
    return s


# n-tuple network: the common "4x6-tuple" (Wu/Yeh et al. 2014-16; moporgic 4x6patt), 8 symmetries each.
BASE_PATTERNS = np.array([[0, 1, 2, 3, 4, 5],
                          [4, 5, 6, 7, 8, 9],
                          [0, 1, 2, 4, 5, 6],
                          [4, 5, 6, 8, 9, 10]], np.int64)


def _isomorphisms():
    """8 maps cell->cell for the symmetries of the square."""
    maps = []
    idx = np.arange(16).reshape(4, 4)
    for k in range(4):
        r = np.rot90(idx, k)
        maps.append(r.flatten())
        maps.append(np.fliplr(r).flatten())
    return np.array(maps)


def build_tuples():
    iso = _isomorphisms()
    out = []
    for p in BASE_PATTERNS:
        for m in iso:
            out.append(m[p])
    return np.array(out, np.int64)  # (32, 6): tuple j belongs to pattern j // 8


TUPLES = build_tuples()
N_PAT = BASE_PATTERNS.shape[0]
PAT_SIZE = 16 ** 6


def new_weights():
    return np.zeros((N_PAT, PAT_SIZE), np.float32)


@njit(cache=True, inline='always')
def _cells(b, cells):
    for i in range(16):
        cells[i] = (b >> np.uint64(4 * i)) & np.uint64(0xF)


@njit(cache=True)
def nt_eval(b, W, TUPLES):
    cells = np.empty(16, np.int64)
    _cells(b, cells)
    s = 0.0
    for j in range(TUPLES.shape[0]):
        k = 0
        for c in range(TUPLES.shape[1]):
            k = k * 16 + cells[TUPLES[j, c]]
        s += W[j // 8, k]
    return s


@njit(cache=True)
def nt_update(b, W, TUPLES, delta):
    """Add delta spread evenly over the 32 weights this board touches."""
    cells = np.empty(16, np.int64)
    _cells(b, cells)
    d = delta / TUPLES.shape[0]
    s = 0.0
    for j in range(TUPLES.shape[0]):
        k = 0
        for c in range(TUPLES.shape[1]):
            k = k * 16 + cells[TUPLES[j, c]]
        W[j // 8, k] += d
        s += W[j // 8, k]
    return s

# ---------------------------------------------------------------- expectimax
# kind 0 = hand heuristic (no score reward, Xiao style), kind 1 = learned value (reward + V, TD style).

@njit(cache=True, inline='always')
def leaf(b, kind, HEUR, W, TUPLES):
    if kind == 0:
        return heur_eval(b, HEUR)
    return nt_eval(b, W, TUPLES)


@njit(cache=True)
def chance_node(after, depth, prob, kind, tabs, HEUR, W, TUPLES, cnt):
    """Value of an afterstate (board after our move, before the random tile)."""
    LEFT, RIGHT, SCORE = tabs
    if depth == 0 or prob < 1e-4:
        cnt[0] += 1
        return leaf(after, kind, HEUR, W, TUPLES)
    n = count_empty(after)
    tot = 0.0
    for i in range(16):
        if (after >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            for j in range(N_SPAWN):
                p = SPAWN_P[j]
                if p == 0.0:
                    continue
                s = after | (np.uint64(j + 1) << np.uint64(4 * i))
                best = 0.0  # dead board scores 0
                for d in range(4):
                    nb, r = move(s, d, LEFT, RIGHT, SCORE)
                    if nb != s:
                        val = chance_node(nb, depth - 1, prob * p / n, kind, tabs, HEUR, W, TUPLES, cnt)
                        if kind == 1:
                            val += r
                        if val > best:
                            best = val
                tot += p * best
    return tot / n


@njit(cache=True)
def expectimax_move(b, depth, kind, tabs, HEUR, W, TUPLES, cnt):
    LEFT, RIGHT, SCORE = tabs
    best_d = -1
    best = -1e30
    for d in range(4):
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        if nb != b:
            val = chance_node(nb, depth - 1, 1.0, kind, tabs, HEUR, W, TUPLES, cnt)
            if kind == 1:
                val += r
            if val > best:
                best = val
                best_d = d
    return best_d

# ---------------------------------------------------------------- nneonneo-exact expectimax (agent 12)
# Mirrors nneonneo/2048-ai 2048.cpp (commit 41e298f): float32 arithmetic, depth_limit = max(3, distinct_tiles - 2)
# counted on chance nodes, prune below cumulative probability 1e-4, transposition table (reuse an entry only if it
# was stored at the same or a shallower curdepth), a fresh table for each root move. Standard spawn rule only (90/10).

def _heur32_segment(seg, w, tot):
    """Add one wall-free segment's heuristic terms to tot, in float32 like build_heur32 (walls on only)."""
    f = np.float32
    s = f(0); empty = 0; merges = 0; prev = 0; counter = 0
    for rank in seg:
        s = f(float(s) + rank ** w['sum_pow'])
        if rank == 0:
            empty += 1
        else:
            if prev == rank:
                counter += 1
            elif counter > 0:
                merges += 1 + counter; counter = 0
            prev = rank
    if counter > 0:
        merges += 1 + counter
    ml = f(0); mr = f(0)
    for i in range(1, len(seg)):
        if seg[i - 1] > seg[i]:
            ml = f(float(ml) + (seg[i - 1] ** w['mono_pow'] - seg[i] ** w['mono_pow']))
        else:
            mr = f(float(mr) + (seg[i] ** w['mono_pow'] - seg[i - 1] ** w['mono_pow']))
    tot = f(tot + f(w['empty_w']) * f(empty))
    tot = f(tot + f(w['merge_w']) * f(merges))
    tot = f(tot - f(w['mono_w']) * min(ml, mr))
    return f(tot - f(w['sum_w']) * s)


def build_heur32(w=XIAO_W):
    """nneonneo's per-row heuristic, accumulated in float32 like 2048.cpp (pow results promoted to double, then
    rounded into float accumulators). With walls on, each wall-free segment of a line is scored on its own (same
    weights, the lost-penalty constant once per line), as in build_heur_table; without walls the table is unchanged."""
    f = np.float32
    h = np.zeros(65536, np.float32)
    for r in range(65536):
        line = [(r >> (4 * i)) & 0xF for i in range(4)]
        if HAS_WALLS:
            tot = f(w['lost'])
            for seg, _ in _segments(line):
                tot = _heur32_segment(seg, w, tot)
            h[r] = tot
            continue
        s = f(0); empty = 0; merges = 0; prev = 0; counter = 0
        for rank in line:
            s = f(float(s) + rank ** w['sum_pow'])  # C: float += double, i.e. add in double then round
            if rank == 0:
                empty += 1
            else:
                if prev == rank:
                    counter += 1
                elif counter > 0:
                    merges += 1 + counter; counter = 0
                prev = rank
        if counter > 0:
            merges += 1 + counter
        ml = f(0); mr = f(0)
        for i in range(1, 4):
            if line[i - 1] > line[i]:
                ml = f(float(ml) + (line[i - 1] ** w['mono_pow'] - line[i] ** w['mono_pow']))
            else:
                mr = f(float(mr) + (line[i] ** w['mono_pow'] - line[i - 1] ** w['mono_pow']))
        tot = f(w['lost']) + f(w['empty_w']) * f(empty)
        tot = f(tot + f(w['merge_w']) * f(merges))
        tot = f(tot - f(w['mono_w']) * min(ml, mr))
        h[r] = f(tot - f(w['sum_w']) * s)
    return h


HEUR32 = build_heur32()
TT_BITS = 21
TT_SIZE = 1 << TT_BITS
TT_MAX_PROBE = 64


def _unpack_col(row):
    return (row | (row << 12) | (row << 24) | (row << 36)) & 0x000F000F000F000F


def build_xmove():
    """XOR-delta tables like nneonneo's execute_move: rows 0 left, 1 right; columns 2 up, 3 down (uint64)."""
    t = np.zeros((4, 65536), np.uint64)
    for r in range(65536):
        t[0, r] = r ^ int(LEFT[r]); t[1, r] = r ^ int(RIGHT[r])
        t[2, r] = _unpack_col(r ^ int(LEFT[r])); t[3, r] = _unpack_col(r ^ int(RIGHT[r]))
    return t


XMOVE = build_xmove()


@njit(cache=True, inline='always')
def x_move(b, d, XM):
    """Board after move d (0 up, 1 down, 2 left, 3 right), no reward: one transpose for up/down."""
    m = np.uint64(0xFFFF)
    if d >= 2:
        k = d - 2
        return (b ^ XM[k, b & m] ^ (XM[k, (b >> np.uint64(16)) & m] << np.uint64(16))
                ^ (XM[k, (b >> np.uint64(32)) & m] << np.uint64(32)) ^ (XM[k, (b >> np.uint64(48)) & m] << np.uint64(48)))
    t = transpose(b)
    k = d + 2
    return (b ^ XM[k, t & m] ^ (XM[k, (t >> np.uint64(16)) & m] << np.uint64(4))
            ^ (XM[k, (t >> np.uint64(32)) & m] << np.uint64(8)) ^ (XM[k, (t >> np.uint64(48)) & m] << np.uint64(12)))


@njit(cache=True, inline='always')
def heur32_eval(b, H32):
    t = transpose(b)
    m = np.uint64(0xFFFF)
    rows = H32[b & m] + H32[(b >> np.uint64(16)) & m] + H32[(b >> np.uint64(32)) & m] + H32[(b >> np.uint64(48)) & m]
    cols = H32[t & m] + H32[(t >> np.uint64(16)) & m] + H32[(t >> np.uint64(32)) & m] + H32[(t >> np.uint64(48)) & m]
    return rows + cols


@njit(cache=True, inline='always')
def count_distinct(b):
    seen = 0
    for i in range(16):
        seen |= 1 << int((b >> np.uint64(4 * i)) & np.uint64(0xF))
    if HAS_WALLS:
        seen &= ~(1 << 15)  # a wall (code 15) is not a tile
    seen >>= 1  # don't count empty cells
    n = 0
    while seen:
        seen &= seen - 1
        n += 1
    return n


@njit(cache=True, inline='always')
def _tt_slot(b):
    # signed index: uint64 mixed with int64 arithmetic would turn into float64 in numba
    return np.int64((b * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - TT_BITS))


@njit(cache=False)  # loading this recursive search from numba's cache segfaults; compile fresh
def x_chance(b, curdepth, limit, cprob, XM, H32, tt, stamp, cnt):
    if cprob < np.float32(1e-4) or curdepth >= limit:
        cnt[0] += 1
        return heur32_eval(b, H32)
    if curdepth < 15:
        k = _tt_slot(b)
        for _ in range(TT_MAX_PROBE):
            e = tt[k]
            if (e.sd >> 4) != stamp:
                break
            if e.key == b:
                if (e.sd & 15) <= curdepth:
                    cnt[1] += 1
                    return e.val
                break
            k = (k + np.int64(1)) & np.int64(TT_SIZE - 1)
    n = count_empty(b)
    cprob = cprob / np.float32(n)
    res = np.float32(0)
    for i in range(16):
        if (b >> np.uint64(4 * i)) & np.uint64(0xF) == 0:
            for j in range(2):  # a 2 (p 0.9) then a 4 (p 0.1) in this cell
                p = np.float32(0.9) if j == 0 else np.float32(0.1)
                s = b | (np.uint64(j + 1) << np.uint64(4 * i))
                # move node (score_move_node): curdepth + 1, best over legal moves, 0 if none
                best = np.float32(0)
                for d in range(4):
                    nb = x_move(s, d, XM)
                    if nb != s:
                        v = x_chance(nb, curdepth + 1, limit, cprob * p, XM, H32, tt, stamp, cnt)
                        if v > best:
                            best = v
                res += best * p
    res = res / np.float32(n)
    if curdepth < 15:  # store (overwrite), like trans_table[board] = entry
        k = _tt_slot(b)
        for _ in range(TT_MAX_PROBE):
            if (tt[k].sd >> 4) != stamp or tt[k].key == b:
                tt[k].key = b; tt[k].val = res; tt[k].sd = (stamp << 4) | curdepth
                break
            k = (k + np.int64(1)) & np.int64(TT_SIZE - 1)
        else:
            cnt[2] += 1  # table too crowded here: not stored
    return res


@njit(cache=False)
def x_score_moves(b, XM, H32, tt, stamp, cnt, out):
    """Fill out[0..3] with nneonneo's score_toplevel_move for each move; returns the next table stamp.
    XM = XMOVE (move tables)."""
    limit = max(3, count_distinct(b) - 2)
    for d in range(4):
        nb = x_move(b, d, XM)
        if nb == b:
            out[d] = np.float32(0)
        else:
            stamp += 1  # fresh transposition table per root move
            out[d] = x_chance(nb, 0, limit, np.float32(1.0), XM, H32, tt, stamp, cnt) + np.float32(1e-6)
    return stamp


@njit(cache=False)
def x_best_move(b, XM, H32, tt, stamp, cnt, out):
    stamp = x_score_moves(b, XM, H32, tt, stamp, cnt, out)
    best = np.float32(0); best_d = -1
    for d in range(4):
        if out[d] > best:
            best = out[d]; best_d = d
    return best_d, stamp


TT_DTYPE = np.dtype([('key', np.uint64), ('val', np.float32), ('sd', np.int32)])  # 16 bytes per slot


def new_tt():
    return np.zeros(TT_SIZE, TT_DTYPE)

# ---------------------------------------------------------------- simple agents

@njit(cache=True)
def simple_move(b, agent, tabs):
    """agent 0 random, 1 greedy score (ties -> preference order), 2 corner (down, left, right, up)."""
    LEFT, RIGHT, SCORE = tabs
    if agent == 0:
        legal = np.empty(4, np.int64); n = 0
        for d in range(4):
            nb, r = move(b, d, LEFT, RIGHT, SCORE)
            if nb != b:
                legal[n] = d; n += 1
        if n == 0:
            return -1
        return legal[np.random.randint(n)]
    order = (1, 2, 3, 0)
    best_d = -1; best = -1.0
    for d in order:
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        if nb != b:
            if agent == 2:
                return d
            if r > best:
                best = r; best_d = d
    return best_d

@njit(cache=True)
def mc_move(b, n_roll, tabs):
    """Flat Monte Carlo (pure rollouts, no knowledge): for each legal move, play n_roll random games
    to the end and pick the move with the best mean total score (as in Goenawan et al. 2020)."""
    LEFT, RIGHT, SCORE = tabs
    best_d = -1; best = -1.0
    for d in range(4):
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        if nb == b:
            continue
        tot = 0.0
        for k in range(n_roll):
            s = spawn(nb); sc = r
            while True:
                a = simple_move(s, 0, tabs)
                if a < 0:
                    break
                s2, r2 = move(s, a, LEFT, RIGHT, SCORE)
                sc += r2
                s = spawn(s2)
            tot += sc
        if tot / n_roll > best:
            best = tot / n_roll; best_d = d
    return best_d

# ---------------------------------------------------------------- play games

@njit(cache=True)
def play_one(seed, agent, depth, tabs, HEUR, W, TUPLES, max_moves):
    """agent: 0 random, 1 greedy, 2 corner, 3 flat Monte Carlo (depth = rollouts per move), 10 heuristic expectimax, 11 n-tuple expectimax.
    Returns score, max rank, moves, leaf evals."""
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board()
    score = 0.0
    moves = 0
    cnt = np.zeros(1, np.int64)
    while moves < max_moves:
        if agent == 3:
            d = mc_move(b, depth, tabs)
        elif agent < 10:
            d = simple_move(b, agent, tabs)
        else:
            d = expectimax_move(b, depth, agent - 10, tabs, HEUR, W, TUPLES, cnt)
        if d < 0:
            break
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        score += r
        b = spawn(nb)
        moves += 1
    return score, max_rank(b), moves, cnt[0]


@njit(cache=True, parallel=True)
def play_many(seeds, agent, depth, tabs, HEUR, W, TUPLES, max_moves):
    n = seeds.shape[0]
    out = np.zeros((n, 4), np.float64)
    for i in prange(n):
        s, m, mv, c = play_one(seeds[i], agent, depth, tabs, HEUR, W, TUPLES, max_moves)
        out[i, 0] = s; out[i, 1] = m; out[i, 2] = mv; out[i, 3] = c
    return out

# ---------------------------------------------------------------- TD learning (Szubert & Jaskowski afterstate TD(0))

@njit(cache=True)
def td_train(n_games, seed0, alpha, W, TUPLES, tabs, log_every):
    """Self-play with greedy afterstate selection; backward TD(0) update at episode end
    (same update as the TDL2048 demo). Returns per-block mean score and 2048 rate."""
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
                    v = r + nt_eval(nb, W, TUPLES)
                    if v > best:
                        best = v; best_d = d; best_nb = nb; best_r = r
            if best_d < 0:
                break
            path_b[T] = best_nb; path_r[T] = best_r; T += 1
            score += best_r
            b = spawn(best_nb)
        # backward update: target for afterstate t is r_{t+1} + V(after_{t+1}); terminal target 0
        target = 0.0
        for t in range(T - 1, -1, -1):
            err = target - nt_eval(path_b[t], W, TUPLES)
            target = path_r[t] + nt_update(path_b[t], W, TUPLES, alpha * err)
        k = g // log_every
        if k < nblk:
            log[k, 0] += score / log_every
            log[k, 1] += (1.0 if max_rank(b) >= 11 else 0.0) / log_every
            log[k, 2] += T / log_every
    return log


@njit(cache=False)
def play_one_x(seed, tabs, XM, max_moves):
    """One game of the nneonneo-exact expectimax on our engine (same seeding as play_one).
    Returns score, max rank, moves, leaf evals, table hits."""
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board()
    score = 0.0; moves = 0; stamp = 0
    cnt = np.zeros(3, np.int64); out = np.zeros(4, np.float32)
    tt = np.zeros(TT_SIZE, TT_DTYPE)
    while moves < max_moves:
        d, stamp = x_best_move(b, XM, HEUR32, tt, stamp, cnt, out)
        if d < 0:
            break
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        score += r
        b = spawn(nb)
        moves += 1
    return score, max_rank(b), moves, cnt[0], cnt[1]


@njit(cache=False, parallel=True)
def play_many_x(seeds, tabs, XM, max_moves):
    out = np.zeros((seeds.shape[0], 5), np.float64)
    for i in prange(seeds.shape[0]):
        s, m, mv, c, h = play_one_x(seeds[i], tabs, XM, max_moves)
        out[i, 0] = s; out[i, 1] = m; out[i, 2] = mv; out[i, 3] = c; out[i, 4] = h
    return out


TABS = (LEFT, RIGHT, SCORE)
AGENTS = {'random': 0, 'greedy': 1, 'corner': 2, 'mc': 3, 'heur': 10, 'ntuple': 11}
