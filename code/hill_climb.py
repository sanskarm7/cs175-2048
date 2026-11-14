"""T2: tune the 6 hand-heuristic weights by hill climbing (local search) at depth 2.
Each try: multiply every weight by exp(0.15*N(0,1)), play 200 games on fixed tuning seeds, keep if mean score improves.
Usage: python3 hill_climb.py <tries> <games_per_try> <out.json> [threads]"""
import numpy as np, sys, json, time, numba
from g2048 import *
tries, gpt, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
numba.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
keys = ['mono_pow', 'mono_w', 'sum_pow', 'sum_w', 'merge_w', 'empty_w']
seeds = np.arange(2_000_000, 2_000_000 + gpt, dtype=np.int64)
W0 = np.zeros((4, 1), np.float32)
def score(w):
    out = play_many(seeds, 10, 2, TABS, build_heur_table(w), W0, TUPLES, 10**7)
    return out[:, 0].mean()
rng = np.random.default_rng(7)
best = dict(XIAO_W); best_s = score(best); hist = [dict(t=0, score=best_s, accepted=True, w=best)]
t0 = time.time()
for t in range(1, tries + 1):
    cand = dict(best)
    for k in keys:
        cand[k] = best[k] * float(np.exp(0.15 * rng.standard_normal()))
    s = score(cand); acc = s > best_s
    if acc: best, best_s = cand, s
    hist.append(dict(t=t, score=s, accepted=bool(acc), w=cand))
    print(t, round(s), 'accepted' if acc else '', round(best_s), flush=True)
json.dump(dict(best=best, best_tuning_score=best_s, start_score=hist[0]['score'], minutes=round((time.time()-t0)/60, 1), history=hist), open(outp, 'w'), indent=1)
json.dump(best, open(outp.replace('.json', '_best_weights.json'), 'w'), indent=1)
