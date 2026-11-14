"""Quick board-size probe. Usage: python3 sizes.py <n> <agent> <param> <games> <max_moves> [weights.npy]"""
import numpy as np, sys, json, time, numba, gN
n, a, p, g, mm = map(int, sys.argv[1:6]); numba.set_num_threads(4)
W = np.load(sys.argv[6]) if len(sys.argv) > 6 else np.zeros((2, 1), np.float32)
seeds = np.arange(1, g + 1, dtype=np.int64); gN.play_many(seeds[:1], n, a, p, W, 3)
t = time.time(); o = gN.play_many(seeds, n, a, p, W, mm); dt = time.time() - t
mx = o[:, 1].astype(int); capped = (o[:, 2] >= mm).mean()
res = dict(n=n, agent=a, param=p, games=g, max_moves=mm, sec=round(dt, 1), mean_score=round(o[:, 0].mean()), mean_moves=round(o[:, 2].mean()),
           share_capped=capped, ms_per_move=round(dt * 4 / o[:, 2].sum() * 1000, 4),
           max_tile_counts={int(2 ** k): int((mx == k).sum()) for k in sorted(set(mx))})
print(json.dumps(res), flush=True)
with open('results/sizes.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
