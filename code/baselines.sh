# Baselines on the 1,000 test seeds (3 threads; training uses the 4th core)
set -e
for a in random greedy corner; do python3 run_agent.py $a $a 0 1 1000 - 3; done
python3 run_agent.py heur_d1 heur 1 1 1000 - 3
python3 run_agent.py heur_d2 heur 2 1 1000 - 3
python3 run_agent.py heur_d3 heur 3 1 1000 - 3
