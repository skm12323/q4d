#!/usr/bin/env bash
# window 11 (short): re-run the repro-set PyTorch replay of the original draft so the anchor file carries the
# position-1 selector margins (rp_orig_mixed predates the margin output), for the anchor-mismatch explanation.
set -u
cd $HOME/draft-train
./venv/bin/python tools/replay.py --cats data/repro.jsonl --feats feats/repro_mixed --out res/rp_orig_mixed_m > /dev/null 2>&1
echo "replay rc=$?"; echo "w11 end"
