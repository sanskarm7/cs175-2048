"""Train the 4x6-tuple network by afterstate TD(0) self-play; save checkpoints.
Usage: python3 train_td.py <alpha> <checkpoints comma-separated, e.g. 10000,30000,100000,300000>"""
import numpy as np, sys, json, time
from g2048 import *
alpha = float(sys.argv[1]); cps = [int(x) for x in sys.argv[2].split(',')]
W = new_weights(); done = 0; t0 = time.time(); logs = []
for cp in cps:
    n = cp - done
    log = td_train(n, 10_000_000 + done, alpha, W, TUPLES, TABS, 1000)
    logs += log.tolist(); done = cp
    np.save(f'W_{cp}.npy', W)
    print(json.dumps(dict(games=cp, minutes=round((time.time()-t0)/60, 1), last_score=round(log[-1,0]), last_r2048=round(log[-1,1],3))), flush=True)
json.dump(dict(alpha=alpha, block=1000, minutes=round((time.time()-t0)/60, 1), log=logs), open('results/train_log.json', 'w'))
