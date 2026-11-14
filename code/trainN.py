"""Train the size-general line table. Usage: python3 trainN.py <n> <games> <alpha> <max_moves>"""
import numpy as np, sys, json, time, gN
n, g, a, mm = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
W = gN.new_weights(n); gN.td_train(n, 2, 1, a, W.copy(), 50); t = time.time(); log = gN.td_train(n, g, 30_000_000, a, W, mm); dt = time.time() - t
np.save(f'WN{n}_{g}.npy', W); blk = max(1, g // 10)
out = dict(n=n, games=g, alpha=a, minutes=round(dt / 60, 1), moves_per_sec=round(log[:, 2].sum() / dt),
           blocks=[dict(games=(i + 1) * blk, mean_score=round(log[i*blk:(i+1)*blk, 0].mean()), mean_moves=round(log[i*blk:(i+1)*blk, 2].mean()),
                        r2048=float((log[i*blk:(i+1)*blk, 1] >= 11).mean())) for i in range(g // blk)])
print(json.dumps(out)); json.dump(out, open(f'results/trainN{n}_{g}.json', 'w'), indent=1)
