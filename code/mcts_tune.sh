# MCTS pilot on tuning seeds 2,000,001+ (never test seeds 1..1000). 50 games per setting.
for s in 100 400; do for C in 0.25 1.0 4.0; do for K in 2 8; do
  python3 run_mcts.py tune_mcts_s${s}_C${C}_K${K} $s $C $K 2000001 50 2
done; done; done
python3 run_mcts.py tune_mcts_s1000_C1.0_K8 1000 1.0 8 2000001 50 2
