"""Summaries and seed duels from results/games_*.json. Usage: python3 analyze.py [A:B ...] (duel pairs by label)"""
import json, sys, glob, math, numpy as np
def load(l): return json.load(open(f'results/games_{l}.json'))
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (100*(c-h), 100*(c+h))
def summary(l):
    r = load(l); s = np.array(r['score']); m = np.array(r['maxrank']); n = len(s)
    row = dict(label=l, n=n, mean_score=round(s.mean()), score_ci=round(1.96*s.std(ddof=1)/math.sqrt(n)) if n > 1 else None, median=round(float(np.median(s))),
               ms_per_move=round(r['ms_per_move_core'], 4), mean_moves=round(np.mean(r['moves'])))
    for t, rk in ((2048, 11), (4096, 12), (8192, 13), (16384, 14)):
        k = int((m >= rk).sum()); lo, hi = wilson(k, n); row[f'r{t}'] = (round(100*k/n, 1), round(lo, 1), round(hi, 1))
    return row
def duel(a, b):
    A, B = load(a), load(b)
    # compare on the seeds both agents played (both ranges start at seed 1)
    assert A['seeds'][0] == B['seeds'][0]
    k = min(len(A['score']), len(B['score']))
    sa, sb = np.array(A['score'][:k]), np.array(B['score'][:k])
    o = np.where(sa > sb, 1.0, np.where(sa < sb, 0.0, 0.5)); n = len(o); m = o.mean(); h = 1.96*o.std(ddof=1)/math.sqrt(n)
    return dict(a=a, b=b, n=n, win=round(100*m, 1), ci=(round(100*(m-h), 1), round(100*(m+h), 1)), wins=int((o == 1).sum()), ties=int((o == .5).sum()),
                verdict='PASS' if m - h > 0.5 else 'FAIL')
if __name__ == '__main__':
    labs = sorted(p[len('results/games_'):-5] for p in glob.glob('results/games_*.json'))
    out = dict(summaries=[summary(l) for l in labs], duels=[duel(*p.split(':')) for p in sys.argv[1:]])
    for r in out['summaries']: print(r)
    for d in out['duels']: print(d)
    json.dump(out, open('results/summary.json', 'w'), indent=1)
