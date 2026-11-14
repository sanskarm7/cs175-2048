"""Monte Carlo Tree Search for 2048 (UCT with chance nodes), as in the proposal.

Tree: decision nodes (a board, we pick a move) -> chance nodes (afterstate, the game adds a tile) -> decision nodes.
One simulation:
  1. Selection: at a decision node pick the move maximising  Q/scale + C*sqrt(ln N / n)  (UCB1).
     At a chance node, sample a tile spawn from the real 90/10 distribution; if that board is already a child go there,
     otherwise add it while the node has fewer than K children ("sampling only a few spawns"); when full, take a random child.
  2. Expansion: a new decision node is added for the first unseen board reached.
  3. Simulation: from there, random moves to the end of the game (fast, no knowledge).
  4. Backpropagation: return = points scored from the root on (tree rewards + rollout points), added to each chance node on the path.
After S simulations the root move with the best mean return is played. scale = running mean return, so C is unit-free.
"""
import numpy as np
from numba import njit, prange
from g2048 import *


@njit(cache=True)
def _rollout(b, tabs):
    LEFT, RIGHT, SCORE = tabs
    sc = 0.0
    while True:
        a = simple_move(b, 0, tabs)
        if a < 0:
            return sc
        nb, r = move(b, a, LEFT, RIGHT, SCORE)
        sc += r
        b = spawn(nb)


@njit(cache=True)
def mcts_move(root, sims, C, K, tabs):
    LEFT, RIGHT, SCORE = tabs
    M = sims + 2
    # decision nodes
    d_board = np.zeros(M, np.uint64); d_N = np.zeros(M, np.int64); d_child = -np.ones((M, 4), np.int64)
    d_exp = np.zeros(M, np.bool_)
    # chance nodes (4 per decision node at most)
    MC = 4 * M
    c_after = np.zeros(MC, np.uint64); c_r = np.zeros(MC); c_N = np.zeros(MC, np.int64); c_W = np.zeros(MC)
    c_kids = -np.ones((MC, K), np.int64); c_nk = np.zeros(MC, np.int64)
    nd = 1; nc = 0
    d_board[0] = root
    path_c = np.empty(4096, np.int64); path_r = np.empty(4096)
    tot_ret = 0.0
    for s in range(sims):
        node = 0; depth = 0; acc = 0.0
        while True:
            # expand decision node: create its legal chance children
            if not d_exp[node]:
                d_exp[node] = True
                for a in range(4):
                    nb, r = move(d_board[node], a, LEFT, RIGHT, SCORE)
                    if nb != d_board[node]:
                        c_after[nc] = nb; c_r[nc] = r; d_child[node, a] = nc; nc += 1
                if node != 0:
                    break  # new leaf: roll out from here
            # select move by UCB1
            best = -1e30; bc = -1
            scale = tot_ret / s if s > 0 else 1.0
            if scale < 1.0:
                scale = 1.0
            for a in range(4):
                c = d_child[node, a]
                if c < 0:
                    continue
                if c_N[c] == 0:
                    u = 1e30 + np.random.random()
                else:
                    u = c_W[c] / c_N[c] / scale + C * np.sqrt(np.log(d_N[node] + 1) / c_N[c])
                if u > best:
                    best = u; bc = c
            if bc < 0:
                break  # game over at this node
            path_c[depth] = bc; path_r[depth] = acc; depth += 1
            acc += c_r[bc]
            # chance: sample spawn
            nb = spawn(c_after[bc])
            nxt = -1
            for k in range(c_nk[bc]):
                if d_board[c_kids[bc, k]] == nb:
                    nxt = c_kids[bc, k]; break
            if nxt < 0:
                if c_nk[bc] < K and nd < M:
                    nxt = nd; d_board[nd] = nb; nd += 1
                    c_kids[bc, c_nk[bc]] = nxt; c_nk[bc] += 1
                elif c_nk[bc] > 0:
                    nxt = c_kids[bc, np.random.randint(c_nk[bc])]
                else:
                    break
            d_N[node] += 1
            node = nxt
            if depth >= 4096:
                break
        d_N[node] += 1
        ret = acc + _rollout(d_board[node], tabs)
        tot_ret += ret
        for i in range(depth):
            c = path_c[i]
            c_N[c] += 1; c_W[c] += ret - path_r[i]  # return counted from this chance node's parent on
    best = -1e30; bd = -1
    for a in range(4):
        c = d_child[0, a]
        if c >= 0 and c_N[c] > 0 and c_W[c] / c_N[c] > best:
            best = c_W[c] / c_N[c]; bd = a
    if bd < 0:  # fall back to any legal move
        for a in range(4):
            if d_child[0, a] >= 0:
                return a
    return bd


@njit(cache=True)
def play_one_mcts(seed, sims, C, K, tabs, max_moves):
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board(); score = 0.0; moves = 0
    while moves < max_moves:
        d = mcts_move(b, sims, C, K, tabs)
        if d < 0:
            break
        nb, r = move(b, d, LEFT, RIGHT, SCORE)
        if nb == b:
            break
        score += r; b = spawn(nb); moves += 1
    return score, max_rank(b), moves


@njit(cache=True, parallel=True)
def play_many_mcts(seeds, sims, C, K, tabs, max_moves):
    out = np.zeros((seeds.shape[0], 3))
    for i in prange(seeds.shape[0]):
        s, m, mv = play_one_mcts(seeds[i], sims, C, K, tabs, max_moves)
        out[i, 0] = s; out[i, 1] = m; out[i, 2] = mv
    return out
