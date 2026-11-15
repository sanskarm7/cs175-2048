# 2048 agents

Learning agents (n-tuple TD, DQN) vs search agents (expectimax, MCTS) on 2048.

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
- mcts.py, run_mcts.py: UCT MCTS with chance nodes. `uv run python run_mcts.py <label> <sims> <C> <K> <first_seed> <n> [threads]`
- hill_climb.py: tunes the hand heuristic's weights.
- analyze.py: summaries and seed duels (`uv run python analyze.py A:B ...`).
- timing.py, bench.py: speed measurements.
- test_engine.py, test_walls.py: engine tests.
- baselines.sh, extra_runs.sh, mcts_tune.sh: run lists.

Seeds: test 1..1000, tuning 2,000,000+, training 10,000,000+.
