---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags: [speculative-decoding, mtp, gguf, qwen4]
---
# Qwen4-35B-A3B MTP layer "N2a" (GGUF sidecar)

The MTP (multi-token prediction, `blk.40.*`) layer used as the draft model by [q4d](https://github.com/skm12323/q4d), packed as a small GGUF that contains only those 30 tensors (594 MB). It is spliced into the public Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` shard 1; the main model weights are not included.

## What it is
- Start: Qwen's updated official MTP layer (2026-12-07, HF revision e45bb952; ModelScope `unsloth/Qwen4-35B-A3B-GGUF` `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`).
- Two rounds of fine-tuning on the main model's own greedy outputs (R2A recipe; round 2 adds coding-agent and code prompts), experts frozen. Recipe and scripts: `docs/draft-train/` in the q4d repository.
- Requantized to the original tensor types of the UD-Q4_K_XL shard.

## Speed with q4d on RTX 5090 (tok/s, greedy, thinking off)
| draft layer | 24 prompts code / prose / zh | coding agent edit / quote / multi |
|---|---|---|
| stock GGUF MTP | 471.7 / 398.6 / 399.5 | 1275.8 / 813.7 / 1091.9 |
| Qwen 12-07 MTP (public, not fine-tuned) | 702.9 / 417.9 / 419.9 | 1345.6 / 1029.7 / 1182.4 |
| **N2a (this file)** | 670.9 / 426.9 / 434.8 | 1341.1 / 1032.5 / 1176.3 |

Against the public 12-07 MTP, N2a is +2% (prose) / +4% (zh), −5% (code), and equal on agent workloads. The draft only affects speed: q4d's output is bit-exact with its own step-by-step greedy decode either way.

## Use
```bash
cp Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf mtp-n2a/        # public Unsloth shard 1
ln -s $PWD/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf mtp-n2a/
PYTHONPATH=<llama.cpp>/gguf-py python tools/mtp_sidecar.py apply qwen4-35b-a3b-mtp-n2a.gguf \
    mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
sha256sum mtp-n2a/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   # must be 705e8213b13b223e57ea3e5fdbc700f5681f5dbc30c902a32ee225c0defe0bf7
```
`apply` checks that every tensor's type, shape and size match, then overwrites only those bytes.

## Checksums
- this file: `4ada5eb72d25841bf1678e8c9bb4e7e5678ea7076e3fb028ae0b5ff8b00164a2`
- expected public shard 1 before patching: `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8`
- shard 1 after patching: `705e8213b13b223e57ea3e5fdbc700f5681f5dbc30c902a32ee225c0defe0bf7`

## License
Apache License 2.0, as the Qwen4-35B-A3B weights it is derived from. Modified from Qwen's MTP layer by fine-tuning and requantization (2026-12).
