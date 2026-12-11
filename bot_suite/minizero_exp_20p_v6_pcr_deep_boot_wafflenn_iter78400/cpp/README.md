# C++ Implementation (`minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400`)

Uses the compiled C++ LibTorch MiniZero binary (`/home/evan/MiniZero/build/galcon/minizero_galcon`) with `exp_20p_v6_pcr_deep_boot_wafflenn.cfg`.

### Default `<= 50 ms` 1-Thread CPU Mode (14-sim Gumbel MCTS, `K=4, m=4, c_scale=0.5`, ~45.5 ms/move)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /home/evan/MiniZero/build/galcon/minizero_galcon \
  -mode console \
  -conf_file bot_suite/minizero_exp_20p_v6_pcr_deep_boot_wafflenn_iter78400/cpp/exp_20p_v6_pcr_deep_boot_wafflenn.cfg \
  -conf_str "nn_file_name=/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_78400.pt:actor_num_simulation=14:actor_sampled_action_size=4:actor_gumbel_sample_size=4:actor_gumbel_sigma_scale_c=0.5:actor_mcts_think_batch_size=1:actor_use_playout_cap_randomization=false:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false"
```

*(Append `:actor_mcts_think_time_limit=0.045` for a strict 47 ms p95 ceiling, or use `actor_num_simulation=200:actor_sampled_action_size=16:actor_gumbel_sample_size=32:actor_gumbel_sigma_scale_c=1.0` for high-budget offline strength.)*
