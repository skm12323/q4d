"""Read feat_export shards: index.jsonl + feats_<k>.bin (BF16 [rows, n_layers, 2048])."""
import json, os
import numpy as np
import torch

N_EMBD = 2048


class FeatSet:
    def __init__(self, d, layers_stored=(20, 24, 28, 32, 36), layers_use=None):
        self.d = d
        self.items = [json.loads(l) for l in open(os.path.join(d, "index.jsonl"), encoding="utf-8")]
        # de-duplicate (resumed exports append): keep the last line per sequence index
        seen = {}
        for it in self.items:
            seen[it["i"]] = it
        self.items = [seen[k] for k in sorted(seen)]
        # P0 gen.py bug: an extra EOS was appended after the server's own EOS -> drop that last row (causal: earlier rows unaffected)
        self.n_fixed_eos = 0
        for it in self.items:
            t = it["toks"]
            if len(t) >= 2 and t[-1] == 248046 and t[-2] == 248046:
                it["toks"] = t[:-1]; it["n"] -= 1; self.n_fixed_eos += 1
                if it.get("mis") and it["mis"][-1] == it["n"]:
                    it["mis"] = it["mis"][:-1]; it["amax_mis"] = it["amax_mis"][:-1]
        self.ls = list(layers_stored)
        self.sel = [self.ls.index(l) for l in (layers_use or layers_stored)]
        self.nl = len(self.ls)
        self._mm = {}

    def mm(self, shard):
        if shard not in self._mm:
            p = os.path.join(self.d, f"feats_{shard}.bin")
            n = os.path.getsize(p) // (2 * self.nl * N_EMBD)
            self._mm[shard] = np.memmap(p, dtype=np.uint16, mode="r", shape=(n, self.nl, N_EMBD))
        return self._mm[shard]

    def feats(self, it, device="cuda"):
        a = self.mm(it["shard"])[it["off"]: it["off"] + it["n"]]
        if self.sel != list(range(self.nl)):
            a = a[:, self.sel]
        t = torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)
        return t.reshape(it["n"], -1).to(device, non_blocking=True)

    def __len__(self):
        return len(self.items)
