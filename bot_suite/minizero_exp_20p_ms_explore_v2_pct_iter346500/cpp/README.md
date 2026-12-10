# C++ Implementation (`minizero_exp_20p_ms_explore_v2_pct_iter346500`)

Uses the compiled C++ LibTorch MiniZero binary (`/home/evan/MiniZero/build/galcon/minizero_galcon`) with `exp_20p_ms_explore_v2_pct.cfg`.

### Run C++ Console Engine (CPU-only, 50-sim Gumbel MCTS)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /home/evan/MiniZero/build/galcon/minizero_galcon \
  -mode console \
  -conf_file bot_suite/minizero_exp_20p_ms_explore_v2_pct_iter346500/cpp/exp_20p_ms_explore_v2_pct.cfg \
  -conf_str "nn_file_name=/home/evan/minizero_runs/exp_20p_ms_explore_v2_pct/model/weight_iter_346500.pt:actor_num_simulation=50:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false"
```
