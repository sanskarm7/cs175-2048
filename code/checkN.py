"""Check gN.py against g2048.py on 4x4 (same rules -> similar averages; RNG use differs so not identical games)."""
import numpy as np, json, time, numba
import gN
numba.set_num_threads(4)
W = np.zeros((2, 1), np.float32)
for name, a, p, n in [('random', 0, 0, 2000), ('greedy', 1, 0, 2000), ('corner', 2, 0, 2000), ('heur_d2', 10, 2, 300)]:
    seeds = np.arange(1, n + 1, dtype=np.int64); t = time.time()
    o = gN.play_many(seeds, 4, a, p, W, 10**6)
    ref = json.load(open(f'results/games_{name}.json'))
    print(name, 'gN mean', round(o[:, 0].mean()), 'g2048 mean', round(np.mean(ref['score'])), 'gN 2048 rate', (o[:, 1] >= 11).mean(), 'ref', np.mean(np.array(ref['maxrank']) >= 11), round(time.time() - t, 1), 's')
