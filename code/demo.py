"""Side-by-side 2048 demo: several agents play the same seeded game in the terminal.

  uv run python code/demo.py normal
  uv run python code/demo.py walls [--board corner|edge|inner|two] [--seed N] [--slow 2] [--fast]

The first run compiles the engine (about 30-60 s)."""
import argparse, os, sys, time

BOARDS = {'corner': '0', 'edge': '1', 'inner': '5', 'two': '5,10'}
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('preset', choices=['normal', 'walls'])
p.add_argument('--board', choices=list(BOARDS), default='inner')
p.add_argument('--seed', type=int, default=1)
p.add_argument('--slow', type=float, default=1.0, help='slow-down factor (2 = half speed)')
p.add_argument('--fast', action='store_true', help='skip the slow single-move start')
p.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'weights'))
a = p.parse_args()

walls = BOARDS[a.board] if a.preset == 'walls' else ''
os.environ['WALLS'] = walls
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.expanduser(f'~/.cache/nc2048/demo_{a.board if walls else "normal"}'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print('loading the engine (first run compiles it, about 30-60 s)...', flush=True)
import numpy as np
from types import SimpleNamespace
from g2048 import TABS, HAS_WALLS, max_rank
from watch_game import start, step, cells, make_agent

W = lambda name: os.path.join(a.weights, name)
if a.preset == 'normal':
    title = 'Normal 4x4 board'
    agents = [('No knowledge', 'flat Monte Carlo, 100 rollouts', dict(agent='mc', rollouts=100)),
              ('Hand-written', 'heuristic, 2 moves ahead', dict(agent='heur', depth=2)),
              ('Learned', 'n-tuple network, greedy', dict(agent='ntuple2', weights=W('j1_r0.npz'), depth=1))]
else:
    title = f'Board with a wall: {a.board} (cell {walls})'
    tag = {'corner': 'wc0', 'edge': 'we1', 'inner': 'wi5', 'two': 'wii510'}[a.board]
    agents = [('Learned, NOT retrained', 'normal-board weights', dict(agent='ntuple2', weights=W('j1_r0.npz'), depth=1)),
              ('No knowledge', 'flat Monte Carlo, 100 rollouts', dict(agent='mc', rollouts=100)),
              ('Learned, retrained', 'retrained on this board', dict(agent='ntuple2', weights=W(f'{tag}_j1_r1.npz'), depth=1))]

games = []
for name, desc, cfg in agents:
    if 'weights' in cfg and not os.path.exists(cfg['weights']):
        sys.exit(f'missing weights file {cfg["weights"]}')
    base = dict(agent='', depth=2, weights=None, rollouts=200, sims=400, C=1.0, K=2)
    pick = make_agent(SimpleNamespace(**{**base, **cfg}))
    b = np.uint64(start(a.seed)); frames = [(cells(b), 0)]; score = 0
    print(f'  playing: {name} ...', flush=True)
    while True:
        d = pick(b)
        if d < 0:
            break
        b, r = step(b, d, TABS); b = np.uint64(b); score += int(r)
        frames.append((cells(b), score))
    games.append(frames)

COL = {0: 250, 1: 230, 2: 229, 3: 216, 4: 209, 5: 203, 6: 196, 7: 228, 8: 227, 9: 226, 10: 220, 11: 214, 12: 208, 13: 202, 14: 160}
WIDTH = 29


def tile(v):
    if HAS_WALLS and v == 15:
        return '\033[48;5;238m\033[38;5;250m' + 'WALL'.center(7) + '\033[0m'
    txt = '' if v == 0 else str(2 ** v)
    return f'\033[48;5;{COL.get(v, 129)}m\033[38;5;16m{txt:^7}\033[0m'


def top(c):
    return 2 ** max(v for v in c if not (HAS_WALLS and v == 15))


def render(k):
    out = ['\033[H\033[2J', f'  \033[1m{title}\033[0m   seed {a.seed}   move {k:,}\n\n']
    out.append('  ' + ''.join(f'\033[1m{n[:WIDTH]:<{WIDTH + 4}}\033[0m' for n, _, _ in agents) + '\n')
    out.append('  ' + ''.join(f'{d[:WIDTH]:<{WIDTH + 4}}' for _, d, _ in agents) + '\n\n')
    for r in range(4):
        line = '  '
        for g in games:
            c, _ = g[min(k, len(g) - 1)]
            line += ' '.join(tile(v) for v in c[4 * r:4 * r + 4]) + '  '
        out.append(line + '\n\n')
    stat = '  '
    for g in games:
        c, s = g[min(k, len(g) - 1)]
        over = k >= len(g) - 1
        txt = f'score {s:>9,}  max {top(c):>5}'
        stat += (f'\033[1;31m{txt}\033[0m' if over else txt).ljust(WIDTH + 4 + (11 if over else 0))
    out.append(stat + '\n')
    out.append('  ' + ''.join(f'{("GAME OVER after " + format(len(g) - 1, ",") + " moves") if k >= len(g) - 1 else "":<{WIDTH + 4}}' for g in games) + '\n')
    sys.stdout.write(''.join(out)); sys.stdout.flush()


longest = max(len(g) for g in games) - 1
k = 0 if not a.fast else 300
while True:
    render(k)
    if k >= longest:
        break
    stepk = 1 if k < 150 else 4 if k < 800 else 15 if k < 3000 else 40
    time.sleep((0.06 if k < 150 else 0.03) * a.slow)
    k = min(longest, k + stepk)
print('\n  Final scores: ' + '   '.join(f'{n}: {g[-1][1]:,} (max tile {top(g[-1][0])})' for (n, _, _), g in zip(agents, games)))
