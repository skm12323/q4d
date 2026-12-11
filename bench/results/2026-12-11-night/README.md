# 12-11 夜间任务（~/night_ab.sh，commit f4a859e）

- A：查找草稿 / 自适应深度参数网格，每组 agent24（1024 token）+ adapt24（256 token），见 `A_summary.md`、`A_*.txt`。
  `Q4D_LOOKUP_P=min,thr,kmax,alpha`（默认 6,0.6,16,0.3），`Q4D_ADAPT=td,tv`（默认 0.65,0.5）。全部 GPU == GREEDY。
- B：`ctl_len.sh` 2K–96K，KV 在显存（`B_ctl_dev.txt`）与 KV 在主机（`B_ctl_host.txt`：LLAMA_KV_HOST=2 + 零拷贝 + ub2048，
  **还没有 ③ 的 GPU 缓存**，已被 12-11 合入的缓存取代：96K 400 tok/s）；llama-bench 预填充 256K / 512K / 1M（KV 在主机、零拷贝），见 `B_pp_summary.txt`。
