# C++ Implementation (`galconzero_0.8.0_waffle`)

Uses the compiled C++ LibTorch MiniZero engine (`minizero_galcon -mode console`) with the frozen TorchScript checkpoint `galcon_bot_arena/bots/galconzero/weights/gz_0.8.0_waffle_iter257300_distill.pt` and `galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg`.

### 1. Real-Time `<= 50 ms` 1-Thread CPU (`gz_0.8.0_waffle_50ms`: `S=14, K=4, m=4, c_scale=0.5`)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /home/evan/MiniZero/build/galcon/minizero_galcon \
  -mode console \
  -conf_file bot_suite/galconzero_0.8.0_waffle/cpp/galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg \
  -conf_str "nn_file_name=galcon_bot_arena/bots/galconzero/weights/gz_0.8.0_waffle_iter257300_distill.pt:actor_num_simulation=14:actor_sampled_action_size=4:actor_gumbel_sample_size=4:actor_gumbel_sigma_scale_c=0.5:actor_mcts_think_batch_size=1:actor_use_playout_cap_randomization=false:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false"
```

### 2. Standard 50-Sim MCTS (`gz_0.8.0_waffle_mcts50`: `S=50, K=8, m=8, c_scale=1.0`)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /home/evan/MiniZero/build/galcon/minizero_galcon \
  -mode console \
  -conf_file bot_suite/galconzero_0.8.0_waffle/cpp/galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg \
  -conf_str "nn_file_name=galcon_bot_arena/bots/galconzero/weights/gz_0.8.0_waffle_iter257300_distill.pt:actor_num_simulation=50:actor_sampled_action_size=8:actor_gumbel_sample_size=8:actor_gumbel_sigma_scale_c=1.0:actor_mcts_think_batch_size=1:actor_use_playout_cap_randomization=false:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false"
```

### 3. High-Budget 200-Sim MCTS (`S=200, K_root=16, K_int=16, m=32, c_scale=1.0`)
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /home/evan/MiniZero/build/galcon/minizero_galcon \
  -mode console \
  -conf_file bot_suite/galconzero_0.8.0_waffle/cpp/galcon_20p_boot_wafflenn_katago_rr_expand_rb.cfg \
  -conf_str "nn_file_name=galcon_bot_arena/bots/galconzero/weights/gz_0.8.0_waffle_iter257300_distill.pt:actor_num_simulation=200:actor_sampled_action_size=16:actor_sampled_root_action_size=16:actor_sampled_root_apply_without_noise=true:actor_gumbel_sample_size=32:actor_gumbel_sigma_scale_c=1.0:actor_mcts_think_batch_size=1:actor_use_playout_cap_randomization=false:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false"
```
