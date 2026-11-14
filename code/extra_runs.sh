# Exploratory (NOT pre-registered): rule change and deeper search.
set -e
# T4: rule change - half of new tiles are 4s (standard: 10%). Models/weights untouched (trained on standard rules).
export NUMBA_CACHE_DIR=/tmp/nc_p50
P2=0.5 python3 run_agent.py p50_heur_d2 heur 2 1 1000 - 3
P2=0.5 python3 run_agent.py p50_heur_d2_tuned heur 2 1 1000 results/t2_hill_best_weights.json 3
P2=0.5 python3 run_agent.py p50_ntuple_d1 ntuple 1 1 1000 W_main.npy 3
P2=0.5 python3 run_agent.py p50_ntuple_d2 ntuple 2 1 1000 W_main.npy 3
P2=0.5 python3 run_agent.py p50_heur_d3 heur 3 1 1000 - 3
unset NUMBA_CACHE_DIR
# deeper search, fewer games
python3 run_agent.py ntuple_d3 ntuple 3 1 200 W_main.npy 3
python3 run_agent.py heur_d4 heur 4 1 12 - 4   # 100 games was too slow (~60 ms/move under load); stopped and rerun with 12
