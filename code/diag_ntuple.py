"""Diagnose where an n-tuple network's predictions go wrong, by game stage (largest tile).
Plays greedy games and records, at every move, the predicted value of the afterstate, the reward and the largest tile.
Usage: python3 code/diag_ntuple.py <weights.npy|weights.npz> <label> [first_seed] [n_games]
(.npy = original 4x6 network; .npz = ntuple2 network, optionally with the large-tile feature)"""
import numpy as np, sys, json
from numba import njit
from g2048 import TABS, TUPLES, move, spawn, init_board, max_rank
from ntuple2 import eval2  # with no large-tile feature, eval2 == g2048.nt_eval exactly (test_ntuple2.py)

STAGES = [(0, 10, '<2048'), (11, 11, '2048'), (12, 12, '4096'), (13, 13, '8192'), (14, 15, '16384+')]


@njit(cache=True)
def play_record(seed, W, L, use_lt, TUPLES, tabs):
    """One greedy game. Returns per-move V(afterstate), reward, largest tile of the afterstate, and the final board."""
    LEFT, RIGHT, SCORE = tabs
    np.random.seed(seed)
    b = init_board()
    n = 0
    vs = np.zeros(200000, np.float64); rs = np.zeros(200000, np.float64); ms = np.zeros(200000, np.int64)
    while True:
        best = -1e30; best_nb = b; best_r = 0.0; found = False
        for d in range(4):
            nb, r = move(b, d, LEFT, RIGHT, SCORE)
            if nb != b:
                v = r + eval2(nb, W, L, use_lt, TUPLES)
                if v > best:
                    best = v; best_nb = nb; best_r = r; found = True
        if not found:
            break
        vs[n] = eval2(best_nb, W, L, use_lt, TUPLES); rs[n] = best_r; ms[n] = max_rank(best_nb); n += 1
        b = spawn(best_nb)
    return vs[:n], rs[:n], ms[:n], b


def cells(b):
    return [(int(b) >> (4 * i)) & 0xF for i in range(16)]


def main():
    wpath, label = sys.argv[1], sys.argv[2]
    s0 = int(sys.argv[3]) if len(sys.argv) > 3 else 4_000_001
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    if wpath.endswith('.npz'):
        z = np.load(wpath); W, L, use_lt = z['W'], z['L'], int(z['use_lt'])
    else:
        W = np.load(wpath); L = np.zeros(8 ** 5, np.float32); use_lt = 0
    acc = {name: dict(n=0, v=0.0, g=0.0, bias=0.0, abs=0.0, td=0.0) for _, _, name in STAGES}
    deaths = []
    for seed in range(s0, s0 + n):
        v, r, m, final = play_record(seed, W, L, use_lt, TUPLES, TABS)
        # actual future points after each afterstate: rewards of later moves
        g = np.concatenate([np.cumsum(r[::-1])[::-1][1:], [0.0]])
        # one-step TD error: r_{t+1} + V(s'_{t+1}) - V(s'_t); terminal target 0
        nxt = np.concatenate([r[1:] + v[1:], [0.0]])
        td = np.abs(nxt - v)
        for lo, hi, name in STAGES:
            k = (m >= lo) & (m <= hi)
            if k.any():
                a = acc[name]; a['n'] += int(k.sum()); a['v'] += float(v[k].sum()); a['g'] += float(g[k].sum())
                a['bias'] += float((v[k] - g[k]).sum()); a['abs'] += float(np.abs(v[k] - g[k]).sum()); a['td'] += float(td[k].sum())
        if m[-1] == 13:  # died with 8192 as the largest tile
            c = cells(final); pos = c.index(13)
            first8k = int(np.argmax(m >= 13))
            deaths.append(dict(seed=seed, moves_after_8192=len(m) - first8k, corner=pos in (0, 3, 12, 15),
                               tiles_ge_1024=sum(x >= 10 for x in c)))
    out = dict(label=label, weights=wpath, seeds=[s0, s0 + n], stages={})
    print(f'== {label}: {n} greedy games, seeds {s0}..{s0 + n - 1}')
    print(f"{'stage':>8} {'positions':>10} {'mean V':>9} {'mean actual':>12} {'bias V-actual':>14} {'mean |V-actual|':>16} {'TD err / V':>11}")
    for _, _, name in STAGES:
        a = acc[name]
        if a['n'] == 0:
            continue
        k = a['n']; row = dict(positions=k, mean_v=a['v'] / k, mean_actual=a['g'] / k, bias=a['bias'] / k,
                               mean_abs_err=a['abs'] / k, td_rel=a['td'] / a['v'] if a['v'] else float('nan'))
        out['stages'][name] = row
        print(f"{name:>8} {k:>10,} {row['mean_v']:>9,.0f} {row['mean_actual']:>12,.0f} {row['bias']:>+14,.0f} "
              f"{row['mean_abs_err']:>16,.0f} {100 * row['td_rel']:>10.2f}%")
    if deaths:
        out['deaths_at_8192'] = dict(games=len(deaths),
                                     median_moves_after_8192=float(np.median([d['moves_after_8192'] for d in deaths])),
                                     share_8192_in_corner=float(np.mean([d['corner'] for d in deaths])),
                                     mean_tiles_ge_1024=float(np.mean([d['tiles_ge_1024'] for d in deaths])))
        dd = out['deaths_at_8192']
        print(f"   games that died at 8192: {dd['games']}; median moves survived after first 8192: {dd['median_moves_after_8192']:.0f}; "
              f"8192 in a corner at death: {100 * dd['share_8192_in_corner']:.0f}%; mean tiles >= 1024 on final board: {dd['mean_tiles_ge_1024']:.1f}")
    json.dump(out, open(f'results/diag_{label}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
