"""Train the 4x6-tuple network (afterstate TD(0), Szubert & Jaskowski 2014 / Jaskowski 2016 style) with a step-down
learning-rate schedule, and test greedy (d1) play on fixed held-out check seeds after every 100k games.
Usage: python3 train_ntuple.py <label> <alpha:games,alpha:games,...>   e.g. 0.4:300000,0.1:300000,0.025:400000
Env RUN=k (default 0) picks the training seed range 10,000,000 + k*100,000,000, so runs are independent.
Progress checks use seeds 3,000,001..3,001,000 (tuning range, never test seeds). Weights go to $WDIR (default ./weights)."""
import numpy as np, sys, json, time, os, numba
from g2048 import *
label = sys.argv[1]; sched = [(float(a), int(n)) for a, n in (x.split(':') for x in sys.argv[2].split(','))]
wdir = os.environ.get('WDIR', 'weights'); os.makedirs(wdir, exist_ok=True)
numba.set_num_threads(int(os.environ.get('THREADS', '3')))
run = int(os.environ.get('RUN', '0')); seed0 = 10_000_000 + run * 100_000_000
W = new_weights(); done = 0; t0 = time.time(); logs = []; stages = []
test = np.arange(3_000_001, 3_001_001, dtype=np.int64)
for alpha, n in sched:
    for chunk in range(0, n, 100_000):
        m = min(100_000, n - chunk)
        log = td_train(m, seed0 + done, alpha, W, TUPLES, TABS, 1000)
        logs += log.tolist(); done += m
        out = play_many(test, 11, 1, TABS, HEUR, W, TUPLES, 10**7)
        st = dict(games=done, alpha=alpha, minutes=round((time.time() - t0) / 60, 1), test_mean=round(out[:, 0].mean()),
                  test_r2048=float((out[:, 1] >= 11).mean()), test_r4096=float((out[:, 1] >= 12).mean()),
                  test_r8192=float((out[:, 1] >= 13).mean()))
        stages.append(st); print(json.dumps(st), flush=True)
        np.save(f'{wdir}/{label}_latest.npy', W)
        json.dump(dict(run=run, seed0=seed0, schedule=sched, stages=stages, block=1000, train_log=logs),
                  open(f'results/train_{label}.json', 'w'))
