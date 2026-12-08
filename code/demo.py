"""Side-by-side 2048 demo: several agents play the same seeded game, animated in a browser window
(or in the terminal with --terminal).

  uv run python code/demo.py normal
  uv run python code/demo.py walls [--board corner|edge|inner|two] [--seed N] [--terminal] [--slow 2] [--fast]

The first run compiles the engine (about 30-60 s)."""
import argparse, json, os, sys, time, webbrowser

BOARDS = {'corner': '0', 'edge': '1', 'inner': '5', 'two': '5,10'}
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('preset', choices=['normal', 'walls'])
p.add_argument('--board', choices=list(BOARDS), default='inner')
p.add_argument('--seed', type=int, default=1)
p.add_argument('--slow', type=float, default=1.0, help='slow-down factor (2 = half speed)')
p.add_argument('--fast', action='store_true', help='skip the slow single-move start')
p.add_argument('--terminal', action='store_true', help='animate in the terminal instead of a browser window')
p.add_argument('--no-open', action='store_true', help='write the page without opening a browser')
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
    agents = [('No knowledge', 'Monte Carlo, 100 rollouts', dict(agent='mc', rollouts=100)),
              ('Hand-written', 'heuristic, 2 moves ahead', dict(agent='heur', depth=2)),
              ('Learned', 'n-tuple network, greedy', dict(agent='ntuple2', weights=W('j1_r0.npz'), depth=1))]
else:
    title = f'Board with a wall: {a.board} (cell {walls})'
    tag = {'corner': 'wc0', 'edge': 'we1', 'inner': 'wi5', 'two': 'wii510'}[a.board]
    agents = [('Learned, NOT retrained', 'normal-board weights', dict(agent='ntuple2', weights=W('j1_r0.npz'), depth=1)),
              ('No knowledge', 'Monte Carlo, 100 rollouts', dict(agent='mc', rollouts=100)),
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

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>2048 demo: %(title)s</title>
<style>
body { margin:0; background:#faf8ef; color:#776e65; font-family:"Clear Sans","Helvetica Neue",Arial,sans-serif; }
h1 { text-align:center; font-size:30px; margin:22px 0 4px; } .sub { text-align:center; font-size:16px; margin-bottom:18px; }
.row { display:flex; justify-content:center; gap:34px; flex-wrap:wrap; padding:0 16px; }
.game { width:340px; } .name { font-size:21px; font-weight:bold; } .desc { font-size:15px; margin:2px 0 8px; min-height:18px; }
.stats { display:flex; justify-content:space-between; margin-bottom:8px; }
.box { background:#bbada0; color:#fff; border-radius:4px; padding:5px 12px; font-size:13px; text-align:center; min-width:110px; }
.box b { display:block; font-size:21px; }
.board { position:relative; background:#bbada0; border-radius:8px; padding:10px; display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.cell { aspect-ratio:1; border-radius:5px; background:rgba(238,228,218,.35); display:flex; align-items:center; justify-content:center;
  font-weight:bold; font-size:32px; }
.wall { background:repeating-linear-gradient(45deg,#4a4239,#4a4239 8px,#5c534a 8px,#5c534a 16px); color:#d8cfc4; font-size:15px; letter-spacing:1px; }
.over { position:absolute; inset:0; border-radius:8px; background:rgba(238,228,218,.72); display:none; flex-direction:column;
  align-items:center; justify-content:center; font-size:30px; font-weight:bold; color:#776e65; }
.over small { font-size:16px; font-weight:normal; margin-top:6px; }
.ctl { display:flex; justify-content:center; align-items:center; gap:10px; margin:22px 0; font-size:15px; }
button { background:#8f7a66; color:#f9f6f2; border:0; border-radius:4px; padding:8px 14px; font-size:15px; font-weight:bold; cursor:pointer; }
input[type=range] { width:320px; }
</style></head><body>
<h1>%(title)s</h1><div class="sub">same seed (%(seed)s) for every agent: same random tiles, same game</div>
<div class="row" id="row"></div>
<div class="ctl"><button id="play">Pause</button><button id="restart">Restart</button><button id="slow">Slower</button><button id="fast">Faster</button>
<span id="mv"></span><input type="range" id="pos" min="0" value="0"></div>
<script>
const G = %(games)s, WALL = %(wall)s;
const BG = {1:'#eee4da',2:'#ede0c8',3:'#f2b179',4:'#f59563',5:'#f67c5f',6:'#f65e3b',7:'#edcf72',8:'#edcc61',9:'#edc850',10:'#edc53f',11:'#edc22e'};
const row = document.getElementById('row'), pos = document.getElementById('pos');
const longest = Math.max(...G.map(g => g.frames.length)) - 1; pos.max = longest;
const views = G.map(g => {
  const el = document.createElement('div'); el.className = 'game';
  el.innerHTML = '<div class="name"></div><div class="desc"></div><div class="stats"><div class="box">SCORE<b class="sc">0</b></div>' +
    '<div class="box">MAX TILE<b class="mt">2</b></div></div><div class="board"></div>';
  el.querySelector('.name').textContent = g.name; el.querySelector('.desc').textContent = g.desc;
  const board = el.querySelector('.board'), cells = [];
  for (let i = 0; i < 16; i++) { const c = document.createElement('div'); c.className = 'cell'; board.appendChild(c); cells.push(c); }
  const over = document.createElement('div'); over.className = 'over'; board.appendChild(over);
  row.appendChild(el); return {el, cells, over, sc: el.querySelector('.sc'), mt: el.querySelector('.mt')};
});
function show(k) {
  G.forEach((g, n) => {
    const v = views[n], f = g.frames[Math.min(k, g.frames.length - 1)]; let top = 0;
    for (let i = 0; i < 16; i++) {
      const x = parseInt(f[0][i], 16), c = v.cells[i];
      if (WALL && x === 15) { c.className = 'cell wall'; c.textContent = 'WALL'; c.style.background = ''; continue; }
      c.className = 'cell'; c.textContent = x ? 2 ** x : ''; if (x > top) top = x;
      c.style.background = x ? (BG[x] || '#3c3a32') : ''; c.style.color = x <= 2 ? '#776e65' : '#f9f6f2';
      c.style.fontSize = x >= 14 ? '20px' : x >= 10 ? '24px' : x >= 7 ? '28px' : '32px';
    }
    v.sc.textContent = f[1].toLocaleString(); v.mt.textContent = 2 ** Math.max(top, 1);
    const done = k >= g.frames.length - 1;
    v.over.style.display = done ? 'flex' : 'none';
    if (done) v.over.innerHTML = 'Game over<small>' + f[1].toLocaleString() + ' points, ' + (g.frames.length - 1).toLocaleString() + ' moves</small>';
  });
  document.getElementById('mv').textContent = 'move ' + k.toLocaleString(); pos.value = k;
}
let k = %(start)s, playing = true, mult = 1 / %(slow)s;
function tick() {
  if (playing && k < longest) {
    const step = k < 150 ? 1 : k < 800 ? 4 : k < 3000 ? 15 : 40;
    k = Math.min(longest, k + Math.max(1, Math.round(step * mult))); show(k);
  }
}
setInterval(tick, 45); show(k);
document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
document.getElementById('restart').onclick = () => { k = 0; playing = true; document.getElementById('play').textContent = 'Pause'; show(k); };
document.getElementById('slow').onclick = () => { mult = Math.max(0.25, mult / 2); };
document.getElementById('fast').onclick = () => { mult = mult * 2; };
pos.oninput = () => { k = +pos.value; show(k); };
</script></body></html>"""

if not a.terminal:
    data = [dict(name=n, desc=d, frames=[[''.join('%x' % v for v in c), sc] for c, sc in g]) for (n, d, _), g in zip(agents, games)]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', f'demo_{a.preset}{"_" + a.board if walls else ""}.html')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, 'w').write(PAGE % dict(title=title, seed=a.seed, games=json.dumps(data, separators=(',', ':')),
                                     wall='true' if HAS_WALLS else 'false', start=300 if a.fast else 0, slow=a.slow))
    if not a.no_open:
        webbrowser.open('file://' + os.path.abspath(out))
    print('  opened ' + os.path.abspath(out))
    print('  final scores: ' + '   '.join(f'{n}: {g[-1][1]:,}' for (n, _, _), g in zip(agents, games)))
    sys.exit(0)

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
