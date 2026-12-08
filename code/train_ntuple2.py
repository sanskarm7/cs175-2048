"""Train the ntuple2 network (TC learning, lambda-returns, optional large-tile feature) to a fixed budget of moves.
Usage: RUN=k python3 code/train_ntuple2.py <label> <mode td|tc> <alpha_or_beta> <lambda> <large_tile 0|1> <move_budget>
  e.g. RUN=0 python3 code/train_ntuple2.py s1_r0 tc 1.0 0.5 1 9.92e9
Env UPDATE=delayed (with H, default 3) uses Jaskowski's online delayed-TD/TC(lambda); default UPDATE=offline is the Step 1 update.
Env LAYOUTS (with WALLS=-) trains one network on several wall layouts, e.g. LAYOUTS='none;0;1'.
Training seeds start at 10,000,000 + RUN * 100,000,000 (same scheme as train_ntuple.py). Progress checks every
CHECK_EVERY games on seeds 3,000,001..3,001,000 (never test seeds). Weights: $WDIR/<label>.npz (W, L)."""
import numpy as np, sys, os, json, time, numba
from g2048 import TABS, TUPLES, HAS_WALLS
from ntuple2 import td_train2, td_train_delayed, td_train_delayed_multi, play_many2, new_weights2

label, mode_s, rate, lam, use_lt, budget = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
mode = {'td': 0, 'tc': 1}[mode_s]
alpha, beta = (rate, 0.0) if mode == 0 else (0.0, rate)
run = int(os.environ.get('RUN', '0')); seed0 = 10_000_000 + run * 100_000_000
wdir = os.environ.get('WDIR', 'weights'); os.makedirs(wdir, exist_ok=True)
UPDATE = os.environ.get('UPDATE', 'offline'); H = int(os.environ.get('H', '3'))  # offline = Step 1; delayed = Jaskowski Alg. 3/4
# LAYOUTS="none;0;1": each training game starts on one of these wall layouts in turn (needs UPDATE=delayed and the wall
# rules on, e.g. WALLS=-); "none" = no wall, otherwise comma-separated wall cells.
LAYOUTS = os.environ.get('LAYOUTS', '').strip()
if LAYOUTS:
    assert UPDATE == 'delayed' and HAS_WALLS, 'LAYOUTS needs UPDATE=delayed and WALLS set (e.g. WALLS=-)'
    starts = np.array([0 if x == 'none' else sum(15 << (4 * int(c)) for c in x.split(',')) for x in LAYOUTS.split(';')], np.uint64)
CHUNK = int(os.environ.get('CHUNK', '10000')); CHECK_EVERY = int(os.environ.get('CHECK_EVERY', '100000'))
numba.set_num_threads(int(os.environ.get('THREADS', '2')))

W, L = new_weights2()
if mode == 1:
    E, A, EL, AL = np.zeros_like(W), np.zeros_like(W), np.zeros_like(L), np.zeros_like(L)
else:
    E = A = np.zeros((1, 1), np.float32); EL = AL = np.zeros(1, np.float32)
check = np.arange(3_000_001, 3_001_001, dtype=np.int64)
done = 0; moves = 0.0; t0 = time.time(); logs = []; stages = []
meta = dict(label=label, run=run, seed0=seed0, mode=mode_s, alpha=alpha, beta=beta, lam=lam, large_tile=use_lt,
            move_budget=budget, chunk=CHUNK, block=1000, update=UPDATE, horizon=H if UPDATE == 'delayed' else None, layouts=LAYOUTS or None)


def checkpoint(final=False):
    out = play_many2(check, 1, W, L, use_lt, TUPLES, TABS, 10 ** 7)
    m = out[:, 1]
    r = {t: float((m >= rk).mean()) for t, rk in ((2048, 11), (4096, 12), (8192, 13), (16384, 14))}
    st = dict(games=done, moves=moves, minutes=round((time.time() - t0) / 60, 1), final=final,
              check_mean=round(float(out[:, 0].mean())), check_r2048=r[2048], check_r4096=r[4096], check_r8192=r[8192],
              check_r16384=r[16384], check_conv_8k_16k=(r[16384] / r[8192]) if r[8192] else None)
    stages.append(st); print(json.dumps(st), flush=True)
    np.savez(f'{wdir}/{label}.npz', W=W, L=L, use_lt=np.int64(use_lt))
    json.dump(dict(meta, stages=stages, train_log=logs), open(f'results/train_{label}.json', 'w'))


while moves < budget:
    if LAYOUTS:
        log = td_train_delayed_multi(CHUNK, seed0 + done, starts, mode, alpha, beta, lam, H, use_lt, W, L, E, A, EL, AL, TUPLES, TABS, 1000)
    elif UPDATE == 'delayed':
        log = td_train_delayed(CHUNK, seed0 + done, mode, alpha, beta, lam, H, use_lt, W, L, E, A, EL, AL, TUPLES, TABS, 1000)
    else:
        log = td_train2(CHUNK, seed0 + done, mode, alpha, beta, lam, use_lt, W, L, E, A, EL, AL, TUPLES, TABS, 1000)
    logs += log.tolist(); done += CHUNK; moves += float(log[:, 2].sum() * 1000)
    if done % CHECK_EVERY == 0:
        checkpoint()
checkpoint(final=True)
