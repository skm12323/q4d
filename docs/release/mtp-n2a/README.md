---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags: [speculative-decoding, mtp, gguf, qwen4]
---

# N2a · Qwen4-35B-A3B MTP draft layer for q4d

**Community modification by the q4d project, December 2026.** We fine-tuned and requantized the MTP layer from [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The upstream weights are Copyright 2026 Alibaba Cloud. This release is distributed under the [Apache License 2.0](https://github.com/skm12323/q4d/blob/main/docs/release/mtp-n2a/LICENSE).

The [mtp-n2a-v1 release](https://github.com/skm12323/q4d/releases/tag/mtp-n2a-v1) contains a GGUF file with just the 30 `blk.40.*` tensors (593,888,288 bytes). It cannot generate text on its own. The file uses a custom `qwen4-mtp-sidecar` layout. Use q4d's patch tool to install it into a **copy** of the first Unsloth UD-Q4_K_XL shard. Other quantizations and direct loading as a draft model are unsupported.

## Installation

Run the commands below in Bash on Linux from the root of a [q4d checkout](https://github.com/skm12323/q4d). The examples assume a Python environment with NumPy and llama.cpp's `gguf-py` package. To install the package from the same llama.cpp checkout used to build q4d, run `python -m pip install "$HOME/src/llama.cpp/gguf-py"`.

1. Download [`qwen4-35b-a3b-mtp-n2a.gguf`](https://github.com/skm12323/q4d/releases/download/mtp-n2a-v1/qwen4-35b-a3b-mtp-n2a.gguf) to `~/Downloads/`.
2. Put both [Unsloth UD-Q4_K_XL shards at revision 85a5118](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL) in `~/models/UD-Q4_K_XL/`. The first shard on the upstream `main` branch has changed. Use the pinned files to reproduce the benchmark model.
3. Allow about 25 GB for the new copy of shard 1. Keep shard 2 in place. The commands below verify all three inputs before writing and stop if the destination directory already exists.

```bash
(
  set -euo pipefail
  base="$HOME/models/UD-Q4_K_XL"
  out="$HOME/models/mtp-n2a"
  sidecar="$HOME/Downloads/qwen4-35b-a3b-mtp-n2a.gguf"
  first=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  second=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf

  check_sha256() { printf '%s  %s\n' "$1" "$2" | sha256sum --check -; }
  check_sha256 4ada5eb72d25841bf1678e8c9bb4e7e5678ea7076e3fb028ae0b5ff8b00164a2 "$sidecar"
  check_sha256 c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8 "$base/$first"
  check_sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 "$base/$second"

  mkdir "$out"
  cp "$base/$first" "$out/$first"
  chmod u+w "$out/$first"
  ln -s "$base/$second" "$out/$second"
  python tools/mtp_sidecar.py apply "$sidecar" "$out/$first"
  check_sha256 705e8213b13b223e57ea3e5fdbc700f5681f5dbc30c902a32ee225c0defe0bf7 "$out/$first"
)
```

If any check fails, stop and verify the input files and paths. The [patch tool](https://github.com/skm12323/q4d/blob/main/tools/mtp_sidecar.py) checks tensor names, types, shapes and sizes before overwriting the matching data in the destination. The SHA-256 checks above also verify the rest of the model.

After the final check passes, follow the [q4d build and run instructions](https://github.com/skm12323/q4d#readme). To select N2a for the benchmark scripts, use the patched first shard:

```bash
export M="$HOME/models/mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
```

## Performance

Single RTX 5090, one request at a time, greedy decoding, thinking off, adaptive MTP depth up to 5, suffix lookup and the 64K draft vocabulary. Values are generated tokens per second in the warmed GPU loop, excluding model loading and prefill. Each column covers eight prompts. Rates use total generated tokens divided by total generation time.

| Draft layer | Code | English | Chinese | Agent edit | Agent quote | Agent multi-turn |
|---|---:|---:|---:|---:|---:|---:|
| Original UD-Q4_K_XL at 85a5118 | 471.7 | 398.6 | 399.5 | 1275.8 | 813.7 | 1091.9 |
| Qwen Dec 7 MTP, requantized | 702.9 | 417.9 | 419.9 | 1345.6 | 1029.7 | 1182.4 |
| **N2a** | **670.9** | **426.9** | **434.8** | **1341.1** | **1032.5** | **1176.3** |

Compared with the Dec 7 MTP, N2a was about 2% faster on English, 4% faster on Chinese and 5% slower on short code. Agent results differed by less than 1%. The agent prompts contain reusable text that benefits suffix lookup. In these tests, q4d's speculative output matched its own greedy tokens. See the [benchmark records](https://github.com/skm12323/q4d/blob/main/bench/BASELINES.md) for comparisons and methodology.

## Training and provenance

- **Starting weights.** Qwen's [December 7 MTP update](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d), obtained as `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from the [Unsloth GGUF distribution](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) via ModelScope.
- **Modifications.** Two rounds of R2A fine-tuning using targets from the main model, with expert weights frozen. Round two added coding and agent prompts. We requantized the layer to match the tensor types of the original UD-Q4_K_XL shard and extracted it as a separate GGUF.
- **Reproduction.** See the [training scripts](https://github.com/skm12323/q4d/tree/main/docs/draft-train/scripts) and [N2 recipe](https://github.com/skm12323/q4d/blob/main/docs/draft-train/scripts/ft_n2.sh). The q4d code is MIT-licensed. The N2a weights retain the Apache 2.0 license included with this release.
