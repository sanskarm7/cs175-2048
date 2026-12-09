# 2048 agents

A learned agent (n-tuple network trained by TD learning) vs search agents (expectimax with a hand-written heuristic, flat Monte Carlo, MCTS) on 2048.
First each agent matches its published result on the standard 4x4 board. Then all agents play boards with walls (dead cells), which, to our knowledge, no published AI work has studied.

## Results

Test seeds never used for training or tuning; n-tuple numbers are 3 training runs x 10,000 games (1,000 at depth 2-3).

**Standard 4x4 board**
| Agent | Mean score | Reach 16384 | Published reference |
|---|---|---|---|
| nneonneo expectimax, rebuilt (follows his public 2048-ai program, MIT license) | 420,653 | 89% | Same move as his program at 1,562,090/1,562,090 positions; reach 32768 28% vs 28.25% (Yeh et al., 2,000 games); median 387,214 vs 387,222 |
| n-tuple J1 (Jaskowski's delayed TC learning), depth 3 | 333,259 | 93.0% | Yeh et al. 3-ply 321,496 / 90.95%; Jaskowski 3-ply 333,010 |
| n-tuple J1, depth 2 | 309,466 | 86.1% | Yeh et al. 2-ply 290,381 / 79.86% |
| n-tuple J1, greedy | 236,191 | 59.4% | Yeh et al. 159,565 / 26.33%; Jaskowski 248,770 (not reproduced: -5.1%) |
| Expectimax + heuristic, depth 3 | 68,103 | 0% | above fixed-depth results we found (Zaky: 80% reach 2048 at depth 3; ours 95.5%) |
| Flat Monte Carlo, 200 rollouts per move | 40,339 | 0% | Ronenz: 80% reach 2048 (reproduced at his budget), 50% reach 4096 (not reproduced: 18%) |
| MCTS, 400 simulations | 36,432 | 0% | no published number; no significant gain over flat Monte Carlo at equal budget |

**Boards with walls** (score kept = mean on the wall board / same agent on 4x4; corner / edge / inner wall)
- Unchanged agents: flat MC 66 / 54 / 39%, heuristic 50 / 38 / 15%, nneonneo 42 / 29 / 14%, n-tuple 15-30 / 8-13 / 2-5%.
- n-tuple retrained per board, depth 3: 139,253 / 139,438 / 113,752 points; beats nneonneo's unchanged agent on the edge and inner boards (2x on inner), loses on the corner board (176,521).
- One n-tuple trained on normal + corner + edge boards: as good as specialists on those boards (better on edge), no transfer to unseen inner walls.
- Two inner walls (cells 5 and 10): every unchanged agent collapses (best: flat MC 2,602); the retrained n-tuple reaches 8,565 (13,220 at depth 3).
- Hand heuristic retuned per wall board: 1.5-2.1x its unchanged score (depth 2).

**Demo:** `uv run python code/demo.py normal` or `uv run python code/demo.py walls` (three agents play the same seeded game side by side in a browser window; `--board corner|edge|inner|two`, `--terminal`).

## Setup
    brew install uv                          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync                                  # Python 3.12, numpy, numba, torch (from uv.lock)
    cd code && uv run python test_engine.py  # engine checks
    uv run python bench.py                   # 1-minute speed check

Run scripts from the repo root (e.g. `uv run python code/run_agent.py ...`); they write to `results/` (git-ignored). Weight files (`*.npy`, `*.pt`) are git-ignored.

## Files (code/)
- g2048.py: 4x4 engine (64-bit board), agents (random, greedy, corner, Monte Carlo, expectimax with hand heuristic or learned table, nneonneo-exact expectimax), TD training. Walls via env `WALLS="5"` or `"0,15"` (`WALLS=-`: wall rules with no fixed wall); use a separate `NUMBA_CACHE_DIR` per wall layout.
- gN.py: NxN engine for larger boards.
- train_td.py, train_ntuple.py: n-tuple TD training. `RUN=0 uv run python code/train_ntuple.py nt2m_r0 0.4:1000000,0.04:500000,0.004:500000`
- run_agent.py: plays one agent on a seed range, saves results/games_<label>.json.
- ntuple2.py, train_ntuple2.py, run_ntuple2.py, test_ntuple2.py, test_delayed.py: n-tuple version 2 (TC learning, lambda-returns, big-tile counter). Train to a fixed move budget: `RUN=0 uv run python code/train_ntuple2.py s1_r0 tc 1.0 0.5 1 9.92e9` (add `UPDATE=delayed H=3` for Jaskowski's online delayed update); test: `uv run python code/run_ntuple2.py <label> weights/s1_r0.npz 1 1 10000`.
- Training on several wall layouts: `WALLS=- LAYOUTS='none;0;1' UPDATE=delayed H=3 RUN=40 uv run python code/train_ntuple2.py gen_r0 tc 1.0 0.5 0 1.0e10` (test_layouts.py).
- run_xexact.py, test_xexact_walls.py: nneonneo-exact expectimax on any board, and its wall checks.
- diag_ntuple.py: prediction error and bias of an n-tuple network by game stage (largest tile).
- demo.py: side-by-side demo of several agents on the same game, in a browser window or the terminal.
- watch_game.py: watch any agent play live in the terminal, or save an animated HTML replay: `uv run python code/watch_game.py --agent heur --depth 3 --seed 7 --html replay.html`
- run_xiao.py, test_xiao.py: run nneonneo/2048-ai (built separately) on our engine; check our rebuild picks the same moves.
- mcts.py, run_mcts.py: UCT MCTS with chance nodes. `uv run python run_mcts.py <label> <sims> <C> <K> <first_seed> <n> [threads]`
- hill_climb.py: tunes the hand heuristic's weights.
- analyze.py: summaries and seed duels (`uv run python analyze.py A:B ...`).
- timing2.py (final comparison), timing.py, bench.py: speed measurements.
- test_engine.py, test_walls.py: engine tests.
- baselines.sh, extra_runs.sh, mcts_tune.sh: run lists.

Seeds: test 1..1000 (1..10,000 for fast agents), tuning 2,000,000+, training 10,000,000+.
