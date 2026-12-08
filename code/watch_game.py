"""Watch one game of any agent, live in the terminal, and optionally save an animated HTML replay.
Usage (from the repo root):
  uv run python code/watch_game.py --agent heur --depth 3 --seed 7
  uv run python code/watch_game.py --agent ntuple2 --weights weights/s1_r0.npz --depth 2 --seed 7 --html replay.html
Agents: random, greedy, corner, mc (--rollouts), heur (--depth), ntuple (.npy, --depth), ntuple2 (.npz, --depth),
        mcts (--sims, --C, --K), xiao (nneonneo-exact expectimax).
Same seed + same agent = same game as in our experiment runs (the engine draws tiles from the seed)."""
import argparse, json, sys, time
import numpy as np
from numba import njit
from g2048 import (TABS, TUPLES, HEUR, HEUR32, XMOVE, move, spawn, init_board, max_rank, simple_move, mc_move,
                   expectimax_move, x_best_move, new_tt, HAS_WALLS, WALL_CELLS)

NAMES = {0: 'up', 1: 'down', 2: 'left', 3: 'right'}


@njit(cache=True)
def start(seed):
    np.random.seed(seed)
    return init_board()


@njit(cache=True)
def step(b, d, tabs):
    nb, r = move(b, d, tabs[0], tabs[1], tabs[2])
    return spawn(nb), r


def cells(b):
    b = int(b)
    return [(b >> (4 * i)) & 0xF for i in range(16)]


def make_agent(a):
    cnt = np.zeros(3, np.int64)
    if a.agent in ('random', 'greedy', 'corner'):
        code = {'random': 0, 'greedy': 1, 'corner': 2}[a.agent]
        return lambda b: simple_move(b, code, TABS)
    if a.agent == 'mc':
        return lambda b: mc_move(b, a.rollouts, TABS)
    if a.agent == 'heur':
        W0 = np.zeros((4, 1), np.float32)
        return lambda b: expectimax_move(b, a.depth, 0, TABS, HEUR, W0, TUPLES, cnt)
    if a.agent == 'ntuple':
        W = np.load(a.weights)
        return lambda b: expectimax_move(b, a.depth, 1, TABS, HEUR, W, TUPLES, cnt)
    if a.agent == 'ntuple2':
        from ntuple2 import best_move2
        z = np.load(a.weights); W, L, lt = z['W'], z['L'], int(z['use_lt'])
        return lambda b: best_move2(b, a.depth, W, L, lt, TUPLES, TABS)
    if a.agent == 'mcts':
        from mcts import mcts_move
        return lambda b: mcts_move(b, a.sims, a.C, a.K, TABS)
    if a.agent == 'xiao':
        tt = new_tt(); out = np.zeros(4, np.float32); state = {'stamp': 0}

        def f(b):
            d, state['stamp'] = x_best_move(b, XMOVE, HEUR32, tt, state['stamp'], cnt, out)
            return d
        return f
    sys.exit(f'unknown agent {a.agent}')


COLORS = {0: 250, 1: 230, 2: 229, 3: 216, 4: 209, 5: 203, 6: 196, 7: 228, 8: 227, 9: 226, 10: 220, 11: 214}


def draw(b, score, moves, last):
    c = cells(b)
    top = max(v for v in c if not (HAS_WALLS and v == 15))
    out = ['\033[H\033[2J', f'  score {score:>9,.0f}   moves {moves:>6,}   max tile {2 ** top:>6}   last move: {last}\n']
    for r in range(4):
        row = ''
        for v in c[4 * r:4 * r + 4]:
            wall = HAS_WALLS and v == 15
            txt = 'wall' if wall else ('' if v == 0 else str(2 ** v))
            col = 240 if wall else COLORS.get(v, 129)
            row += f'\033[48;5;{col}m\033[38;5;16m{txt:^7}\033[0m '
        out.append('  ' + row + '\n')
    sys.stdout.write(''.join(out)); sys.stdout.flush()


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>2048 replay: %(title)s</title>
<style>
:root { --bg:#faf8ef; --fg:#3c3a32; --board:#bbada0; --empty:#cdc1b4; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#1e1d1a; --fg:#eee4da; --board:#3a352f; --empty:#4a443c; } }
body { background:var(--bg); color:var(--fg); font-family:system-ui,sans-serif; margin:0; padding:16px; }
.wrap { max-width:460px; margin:auto; } h1 { font-size:20px; margin:0 0 4px } .sub { font-size:13px; opacity:.8; margin-bottom:12px }
.board { background:var(--board); border-radius:8px; padding:8px; display:grid; grid-template-columns:repeat(4,1fr); gap:8px; aspect-ratio:1; }
.cell { border-radius:6px; display:flex; align-items:center; justify-content:center; font-weight:700; background:var(--empty); font-size:clamp(14px,6vw,28px); }
.stats { display:flex; justify-content:space-between; margin:10px 0; font-size:14px; }
.ctl { display:flex; gap:8px; align-items:center; flex-wrap:wrap } button { padding:6px 12px; border-radius:6px; border:1px solid #999; background:transparent; color:var(--fg); }
input[type=range] { flex:1; min-width:120px }
</style></head><body><div class="wrap">
<h1>%(title)s</h1><div class="sub">%(sub)s</div>
<div class="stats"><span id="score"></span><span id="mv"></span><span id="mt"></span></div>
<div class="board" id="board"></div>
<div class="stats"><span id="last"></span></div>
<div class="ctl"><button id="play">Pause</button><button id="slow">Slower</button><button id="fast">Faster</button>
<input type="range" id="pos" min="0" value="0"></div></div>
<script>
const F = %(frames)s; const WALL = %(wall)s;
const tile = {0:['var(--empty)','#776e65'],1:['#eee4da','#776e65'],2:['#ede0c8','#776e65'],3:['#f2b179','#f9f6f2'],4:['#f59563','#f9f6f2'],
 5:['#f67c5f','#f9f6f2'],6:['#f65e3b','#f9f6f2'],7:['#edcf72','#f9f6f2'],8:['#edcc61','#f9f6f2'],9:['#edc850','#f9f6f2'],10:['#edc53f','#f9f6f2'],
 11:['#edc22e','#f9f6f2']};
const names = ['up','down','left','right']; const board = document.getElementById('board'); const pos = document.getElementById('pos');
pos.max = F.length - 1; for (let i = 0; i < 16; i++) { const d = document.createElement('div'); d.className = 'cell'; board.appendChild(d); }
let i = 0, playing = true, speed = Math.max(1, Math.round(F.length / 600));
function show(k) { const f = F[k]; const c = board.children;
 for (let j = 0; j < 16; j++) { const v = f[0][j]; const w = WALL && v === 15; const t = w ? ['#5b5248','#d8d0c4'] : (tile[v] || ['#3c3a32','#f9f6f2']);
  c[j].textContent = w ? 'wall' : (v ? 2 ** v : ''); c[j].style.background = t[0]; c[j].style.color = t[1]; }
 document.getElementById('score').textContent = 'score ' + f[1].toLocaleString();
 document.getElementById('mv').textContent = 'move ' + k.toLocaleString() + ' / ' + (F.length - 1).toLocaleString();
 document.getElementById('mt').textContent = 'max tile ' + 2 ** Math.max(...f[0].filter(v => !(WALL && v === 15)));
 document.getElementById('last').textContent = f[2] >= 0 ? 'played: ' + names[f[2]] : 'game over'; pos.value = k; }
function tick() { if (playing) { i = Math.min(F.length - 1, i + speed); show(i); if (i === F.length - 1) playing = false; } }
setInterval(tick, 40); show(0);
document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
document.getElementById('slow').onclick = () => { speed = Math.max(1, Math.floor(speed / 2)); };
document.getElementById('fast').onclick = () => { speed = speed * 2; };
pos.oninput = () => { i = +pos.value; show(i); };
</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agent', required=True); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--depth', type=int, default=2); p.add_argument('--weights')
    p.add_argument('--rollouts', type=int, default=200); p.add_argument('--sims', type=int, default=400)
    p.add_argument('--C', type=float, default=1.0); p.add_argument('--K', type=int, default=2)
    p.add_argument('--delay', type=float, default=0.02, help='seconds between frames in the terminal (0 = only show the end)')
    p.add_argument('--html', help='also save an animated replay to this HTML file')
    p.add_argument('--max-moves', type=int, default=10 ** 7)
    a = p.parse_args()
    pick = make_agent(a)
    b = np.uint64(start(a.seed)); score = 0.0; moves = 0; frames = [[cells(b), 0, -1]]; t0 = time.time()
    while moves < a.max_moves:
        d = pick(b)
        if d < 0:
            break
        b, r = step(b, d, TABS); b = np.uint64(b); score += r; moves += 1
        frames[-1][2] = int(d); frames.append([cells(b), int(score), -1])
        if a.delay > 0:
            draw(b, score, moves, NAMES[int(d)]); time.sleep(a.delay)
    draw(b, score, moves, 'game over')
    print(f'\n  {a.agent} (seed {a.seed}): score {score:,.0f}, max tile {2 ** int(max_rank(b))}, {moves:,} moves, {time.time() - t0:.1f} s')
    if a.html:
        title = f'{a.agent}' + (f' depth {a.depth}' if a.agent in ('heur', 'ntuple', 'ntuple2') else '')
        board = f'walls at cell {",".join(map(str, WALL_CELLS))} &middot; ' if WALL_CELLS else ''
        sub = f'{board}seed {a.seed} &middot; final score {score:,.0f} &middot; max tile {2 ** int(max_rank(b))} &middot; {moves:,} moves'
        open(a.html, 'w').write(HTML % dict(title=title, sub=sub, frames=json.dumps(frames, separators=(',', ':')),
                                            wall='true' if HAS_WALLS else 'false'))
        print(f'  replay saved to {a.html} (open it in a browser)')


if __name__ == '__main__':
    main()
