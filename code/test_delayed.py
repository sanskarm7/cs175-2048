"""Check td_train_delayed against an independent plain-Python implementation of Jaskowski 2018, Alg. 3 and 4
(delayed-TD(lambda) / delayed-TC(lambda)). Both must give bit-identical weights after a few games.
Usage: python3 code/test_delayed.py"""
import numpy as np
from numba import njit
from g2048 import TABS, TUPLES, move, spawn, init_board
from ntuple2 import td_train_delayed, eval2, new_weights2

M = TUPLES.shape[0]  # 32 lookups (no large-tile feature here)


@njit(cache=True)
def start(seed):
    np.random.seed(seed)
    return init_board()


@njit(cache=True)
def mv(b, d, tabs):
    return move(b, d, tabs[0], tabs[1], tabs[2])


@njit(cache=True)
def sp(b):
    return spawn(b)


def keys(b):
    c = [(int(b) >> (4 * i)) & 0xF for i in range(16)]
    out = []
    for j in range(M):
        k = 0
        for cell in TUPLES[j]:
            k = k * 16 + c[cell]
        out.append((j // 8, k))
    return out


def ref_update(b, delta, mode, alpha, beta, W, E, A):
    """Alg. 4 ACTUALTCUPDATE (mode 1) or Alg. 3 ACTUALTDUPDATE (mode 0), one lookup at a time, float32 storage."""
    for p, k in keys(b):
        if mode == 0:
            W[p, k] = np.float32(float(W[p, k]) + (alpha * delta) / M)
        else:
            # |E| / A is a float32 / float32 division in the numba code, so it is computed in float32 here too
            a = float(abs(E[p, k]) / A[p, k]) if float(A[p, k]) != 0.0 else 1.0
            W[p, k] = np.float32(float(W[p, k]) + beta * a * delta / M)
            E[p, k] = np.float32(float(E[p, k]) + delta)
            A[p, k] = np.float32(float(A[p, k]) + abs(delta))


def cum(deltas, j, upto, lam):
    tot, w = 0.0, 1.0
    for k in range(upto + 1):
        tot += w * deltas[j + k]; w *= lam
    return tot


def ref_train(n_games, seed0, mode, alpha, beta, lam, h, W, L, E, A):
    for g in range(n_games):
        b = np.uint64(start(seed0 + g)); path = []; deltas = []
        while True:
            best, best_nb, best_r = -1e30, None, 0.0
            for d in range(4):
                nb, r = mv(b, d, TABS); nb = np.uint64(nb)
                if nb != b:
                    v = r + eval2(nb, W, L, 0, TUPLES)
                    if v > best:
                        best, best_nb, best_r = v, nb, r
            if best_nb is None:
                break
            if path:
                deltas.append(best_r + eval2(best_nb, W, L, 0, TUPLES) - eval2(path[-1], W, L, 0, TUPLES))
                j = len(path) - 1 - h
                if j >= 0:
                    ref_update(path[j], cum(deltas, j, h, lam), mode, alpha, beta, W, E, A)
            path.append(best_nb)
            b = np.uint64(sp(best_nb))
        T = len(path)
        if T:
            deltas.append(-eval2(path[-1], W, L, 0, TUPLES))
            j = T - 1 - h
            if j >= 0:
                ref_update(path[j], cum(deltas, j, h, lam), mode, alpha, beta, W, E, A)
            for j in range(max(0, T - h), T):
                ref_update(path[j], cum(deltas, j, T - 1 - j, lam), mode, alpha, beta, W, E, A)


d2 = np.zeros((1, 1), np.float32); d1 = np.zeros(1, np.float32)
for name, mode, alpha, beta, lam, h in (('delayed-TC(0.5), h=3', 1, 0.0, 1.0, 0.5, 3), ('delayed-TD(0.5), h=3', 0, 0.4, 0.0, 0.5, 3),
                                        ('online TD(0), h=0', 0, 0.4, 0.0, 0.0, 0)):
    Wa, La = new_weights2(); Wb, Lb = new_weights2()
    Ea, Aa = (np.zeros_like(Wa), np.zeros_like(Wa)) if mode else (d2, d2)
    Eb, Ab = (np.zeros_like(Wb), np.zeros_like(Wb)) if mode else (d2, d2)
    td_train_delayed(3, 9_200_000, mode, alpha, beta, lam, h, 0, Wa, La, Ea, Aa, d1, d1, TUPLES, TABS, 1)
    ref_train(3, 9_200_000, mode, alpha, beta, lam, h, Wb, Lb, Eb, Ab)
    same = np.array_equal(Wa, Wb) and (not mode or (np.array_equal(Ea, Eb) and np.array_equal(Aa, Ab)))
    assert same, name
    print(f'{name}: numba == plain-Python reference after 3 games ({int((Wa != 0).sum()):,} weights touched)')
    del Wa, Wb, Ea, Aa, Eb, Ab

# a longer delayed-TC run stays finite and learns
W, L = new_weights2(); E = np.zeros_like(W); A = np.zeros_like(W)
log = td_train_delayed(500, 9_300_000, 1, 0.0, 1.0, 0.5, 3, 0, W, L, E, A, d1, d1, TUPLES, TABS, 100)
assert np.isfinite(log).all() and np.isfinite(W).all()
print('500-game delayed-TC run: finite; mean score per 100 games:', [round(x) for x in log[:, 0]])
print('all delayed-update checks passed')
