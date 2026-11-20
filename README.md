# 2048 agents

Learning agents (n-tuple TD, DQN) vs search agents (expectimax, MCTS) on 2048.
First each agent matches its published result on the standard 4x4 board. Then all agents play boards with walls (dead cells), which, to our knowledge, no published AI work has studied.

## Status

**Done**
- Game engine with walls and larger boards; tests pass.
- Expectimax (hand heuristic, depth 3): reaches 2048 in 95.5% of games.
- nneonneo's expectimax (the strongest published hand-heuristic agent; follows his public 2048-ai program, MIT license) rebuilt in our engine. It plays identically to the original at all 1,562,090 positions over 100 test games, and matches the published results (reach 32768: 28% vs 28.25% over 2,000 games in Yeh et al.; median score 387,214 vs 387,222).
- n-tuple (3 networks, 2M training games each, 10,000 test games): reaches 2048 in 99.4% of games alone and 99.9% inside depth-2 expectimax, at or above Yeh et al. up to the 8192 tile. Below Yeh at 16384 (7.6% vs 26.3% alone, 33% vs 80% at depth 2) and on mean score (158k vs 160k alone, 208k vs 290k at depth 2). Yeh trained 7.5x longer and used an extra large-tile feature; we have not tested which causes the gap.
- Flat Monte Carlo (200 random games per possible move): reaches 2048 in 89.3% of 1,000 test games, above the published 80%, but 4096 in 26.8% vs the published 50% (which used half our budget).
- MCTS (400 simulations per move): reaches 2048 in 84.4% of 1,000 test games. Loses to flat Monte Carlo at these settings, which used up to twice as many random games per move.
- Diagnosis of the n-tuple gap: its predictions are accurate early in the game but over-optimistic once an 8192 is on the board (expects ~78k more points, gets ~45k). It can't tell how late the game is.
- n-tuple version 2 (code/ntuple2.py: adaptive step sizes per weight, multi-step updates, big-tile counter; same training compute). Late-game predictions are no longer over-optimistic in any run. In 2 of 3 training runs it reaches 16384 in 53% / 52% of games alone (old version: ~8%, Yeh et al.: 26%) and 82% / 83% at depth 2 (Yeh: 80%), with a depth-2 mean score of 297k / 300k (Yeh: 290k). The third run fell into a trap: it learned to avoid building 16384 and never reaches it. So the recipe works but is not yet reliable.

**Targets (published results to match)**
- n-tuple: Yeh et al. (same network): 96.9% reach 2048 and 26.3% reach 16384 alone; 99.8% and 79.9% at depth 2.
- Expectimax: nneonneo's agent (his 100 games: 100% reach 8192, 94% reach 16384, 36% reach 32768; Yeh et al.'s 2,000 games of his program: 28% reach 32768, mean 432,557).
- DQN: beat Li & Peng 2021 (4.0% reach 512), the weakest documented DQN; stretch: mean score about 11k (Guei et al. 2016). No peer-reviewed DQN reaches 2048.
- MCTS: no published number exists; compare against flat Monte Carlo at the same budget.

**Next**
- Copy Jaskowski's TC method exactly (online delayed updates, no big-tile counter; code ready, verified): does it reproduce his published score (~249k greedy at our budget; we are 8-9% below), and was the big-tile counter what broke the failed run?
- MCTS vs flat Monte Carlo at the same budget per move.
- DQN: first working agent, then compare input encodings.
- Walls: all agents on boards with dead cells.

## Setup
    brew install uv                          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync                                  # Python 3.12, numpy, numba, torch (from uv.lock)
    cd code && uv run python test_engine.py  # engine checks
    uv run python bench.py                   # 1-minute speed check

Run scripts from the repo root (e.g. `uv run python code/run_agent.py ...`); they write to `results/` (git-ignored). Weight files (`*.npy`, `*.pt`) are git-ignored.

## Files (code/)
- g2048.py: 4x4 engine (64-bit board), agents (random, greedy, corner, Monte Carlo, expectimax with hand heuristic or learned table), TD training. Walls via env `WALLS="5"` or `"0,15"`; use a separate `NUMBA_CACHE_DIR` per wall layout.
- gN.py: NxN engine for larger boards.
- train_td.py, train_ntuple.py: n-tuple TD training. `RUN=0 uv run python code/train_ntuple.py nt2m_r0 0.4:1000000,0.04:500000,0.004:500000`
- run_agent.py: plays one agent on a seed range, saves results/games_<label>.json.
- ntuple2.py, train_ntuple2.py, run_ntuple2.py, test_ntuple2.py, test_delayed.py: n-tuple version 2 (TC learning, lambda-returns, big-tile counter). Train to a fixed move budget: `RUN=0 uv run python code/train_ntuple2.py s1_r0 tc 1.0 0.5 1 9.92e9` (add `UPDATE=delayed H=3` for Jaskowski's online delayed update); test: `uv run python code/run_ntuple2.py <label> weights/s1_r0.npz 1 1 10000`.
- diag_ntuple.py: prediction error and bias of an n-tuple network by game stage (largest tile).
- watch_game.py: watch any agent play live in the terminal, or save an animated HTML replay: `uv run python code/watch_game.py --agent heur --depth 3 --seed 7 --html replay.html`
- run_xiao.py, test_xiao.py: run nneonneo/2048-ai (built separately) on our engine; check our rebuild picks the same moves.
- mcts.py, run_mcts.py: UCT MCTS with chance nodes. `uv run python run_mcts.py <label> <sims> <C> <K> <first_seed> <n> [threads]`
- hill_climb.py: tunes the hand heuristic's weights.
- analyze.py: summaries and seed duels (`uv run python analyze.py A:B ...`).
- timing.py, bench.py: speed measurements.
- test_engine.py, test_walls.py: engine tests.
- baselines.sh, extra_runs.sh, mcts_tune.sh: run lists.

Seeds: test 1..1000 (1..10,000 for fast agents), tuning 2,000,000+, training 10,000,000+.
