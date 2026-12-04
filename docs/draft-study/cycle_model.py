#!/usr/bin/env python3
"""Engine cycle model for speculative decoding (opus.md §5.3-5.5 with measured expert unions).

verify(T) = (B_dense + B_exp * U(T)) / BW + OVH      B_dense = 2.61 GB (3.28 GB/token minus 0.67 GB of 8 experts)
                                                      B_exp = 0.0835 GB per distinct expert per layer-set (668 MB / 8)
cycle = verify(T) + draft cost;  tok/s = E / cycle;  "margin" = x0.85 as in M0-RESULTS.md.
"""
BW, OVH = 1.55e12, 0.12e-3
B_DENSE, B_EXP = 2.61e9, 0.0835e9

U_OPUS = {1: 8, 2: 14, 3: 19.5, 4: 24.5, 5: 29, 6: 33, 7: 37, 8: 40}
# measured on the greedy continuations (res/union_q4.txt), 25 prompts, 5,678 tokens
U_PROSE = {1: 8.00, 2: 11.85, 3: 14.99, 4: 17.69, 5: 20.09, 6: 22.26, 7: 24.24, 8: 26.06, 9: 27.8, 10: 29.4, 11: 31.0, 12: 32.5, 13: 34.0}
U_CODE = {1: 8.00, 2: 12.80, 3: 16.79, 4: 20.33, 5: 23.54, 6: 26.51, 7: 29.26, 8: 31.83, 9: 34.3, 10: 36.6, 11: 38.8, 12: 40.9, 13: 43.0}
# T=9..13 extrapolated (+~1.5-2.3 per row) for tree verification


def verify_ms(T, U):
    return ((B_DENSE + B_EXP * U[T]) / BW + OVH) * 1e3


def mtp_draft_ms(steps):          # catch-up batch 0.11 ms (+ first draft), then 0.09 ms per extra single-row step (32K sub-vocab head)
    return 0.11 + 0.09 * max(steps - 1, 0)


def df2_draft_ms(head="sub", wq="q8"):
    w = {"bf16": 536e6, "q8": 285e6, "q4": 150e6}[wq]       # 5 layers + fc projector, selector rows via get_rows
    h = {"full": 417e6, "sub": 55e6}[head]                   # target LM head (Q6_K) or 32K sub-vocab copy
    return ((w + h) / BW + 0.05e-3) * 1e3


def tps(E, cyc):
    return E / cyc * 1e3


def row(name, T, E, draft, U):
    c = verify_ms(T, U) + draft
    return f"| {name} | {T} | {E:.2f} | {c:.2f} | {tps(E, c):.0f} | {0.85 * tps(E, c):.0f} | {600 * c / 1e3:.2f} / {706 * c / 1e3:.2f} |"


if __name__ == "__main__":
    print("verify ms by T (opus U / measured prose U / measured code U):")
    for T in range(1, 9):
        print(f"  T={T}: {verify_ms(T, U_OPUS):.2f} / {verify_ms(T, U_PROSE):.2f} / {verify_ms(T, U_CODE):.2f}")
    print()
    print("| config | T rows | E | cycle ms | ideal tok/s | x0.85 | E needed for 600 ideal / 600 after margin |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    # measured E (prose(all) / code), from res/*.jsonl
    for lbl, U, Es in (("prose", U_PROSE, {1: 1.595, 2: 1.770, 3: 1.799, 4: 1.804}),
                       ("code", U_CODE, {1: 1.938, 2: 2.449, 3: 2.643, 4: 2.710})):
        print(row(f"no spec ({lbl})", 1, 1.0, 0.0, U))
        for d in (1, 2, 3, 4):
            print(row(f"MTP chain d={d} ({lbl}, measured)", d + 1, Es[d], mtp_draft_ms(d), U))
    # MTP trees, prose, from the hit@k table (res/mtp_prob_d3.jsonl analysis), assuming alt branches have the same
    # conditional hit rates as the main branch
    h1 = {1: .600, 2: .736, 3: .791, 4: .828}
    h2 = {1: .320, 2: .429, 3: .486, 4: .517}
    h3 = {1: .185, 2: .244}
    trees = [
        ("MTP tree top3@d1 + chain d2 (prose)", 1 + 3 + 1, 1 + h1[3] + h1[1] * h2[1], mtp_draft_ms(2)),
        ("MTP tree top4@d1 + top2@d2 on main (prose)", 1 + 4 + 2, 1 + h1[4] + h1[1] * h2[2], mtp_draft_ms(2)),
        ("MTP tree 3x2 full (prose)", 1 + 3 + 6, 1 + h1[3] + h1[3] * h2[2], 0.11 + 0.09 + 0.06),
        ("MTP tree 4x3 + d3 chain on main (prose)", 1 + 4 + 12 + 1, 1 + h1[4] + h1[4] * h2[3] + h1[1] * h2[1] * h3[1], 0.11 + 0.09 + 0.09 + 0.06),
    ]
    for name, T, E, dr in trees:
        U = dict(U_PROSE)
        for t in range(14, 19):
            U[t] = U[13] + 1.5 * (t - 13)
        print(row(name, T, E, dr, U))
    # DFlash2
    for lbl, U, Es in (("prose, llama.cpp tap", U_PROSE, {3: 1.552, 4: 1.562, 7: 1.567}),
                       ("code, llama.cpp tap", U_CODE, {3: 2.327, 4: 2.480, 7: 2.620})):
        for n in (3, 4, 7):
            print(row(f"DFlash2 n={n} ({lbl}), q8+subvocab", n + 1, Es[n], df2_draft_ms("sub", "q8"), U))
    print()
    print("E needed for DFlash2 to reach 600 after margin (q8 + sub-vocab draft):")
    for n in (2, 3, 4, 5, 6, 7):
        c = verify_ms(n + 1, U_PROSE) + df2_draft_ms()
        print(f"  n={n}: T={n+1} cycle {c:.2f} ms  E >= {706 * c / 1e3:.2f}  (ideal-600: {600 * c / 1e3:.2f})")
    print(f"DFlash2 draft ms: q8+sub {df2_draft_ms():.2f}, bf16+full {df2_draft_ms('full', 'bf16'):.2f}")


# ---------------------------------------------------------------------------------------------
# static-stat tree optimiser (EAGLE-2 style): pick the N nodes with the highest path probability.
# h[d] = cumulative hit@k list for k = 1,2,3,4,8 at depth d (conditional on a correct path), from analyze.py tree.
def rank_probs(hk):
    t1, t2, t3, t4, t8 = hk
    step = (t8 - t4) / 4
    cum = [t1, t2, t3, t4, t4 + step, t4 + 2 * step, t4 + 3 * step, t8]
    return [cum[0]] + [max(cum[i] - cum[i - 1], 0) for i in range(1, 8)]


def best_tree(h, max_depth, N):
    import heapq
    rp = {d: rank_probs(h[min(d, max(h))]) for d in range(1, max_depth + 1)}
    heap = [(-rp[1][r], 1, (r,)) for r in range(8)]
    heapq.heapify(heap)
    chosen, depth_max = [], 0
    while heap and len(chosen) < N:
        negp, d, path = heapq.heappop(heap)
        chosen.append(-negp)
        depth_max = max(depth_max, d)
        if d < max_depth:
            for r in range(8):
                heapq.heappush(heap, (negp * rp[d + 1][r], d + 1, path + (r,)))
    return 1 + sum(chosen), depth_max


H_MTP_PROSE = {1: (.600, .736, .791, .828, .886), 2: (.320, .429, .486, .517, .611), 3: (.185, .244, .293, .322, .396)}
H_DF2_PROSE = {1: (.475, .597, .652, .688, .752), 2: (.418, .519, .573, .609, .672), 3: (.375, .469, .531, .571, .615),
               4: (.40, .50, .55, .60, .66), 5: (.40, .50, .55, .60, .66), 6: (.40, .50, .55, .60, .66), 7: (.40, .50, .55, .60, .66)}
H_DF2_PROSE_EN = {1: (.540, .674, .736, .776, .833), 2: (.470, .584, .635, .676, .743), 3: (.426, .543, .601, .649, .686),
                  4: (.45, .55, .60, .65, .70), 5: (.45, .55, .60, .65, .70), 6: (.45, .55, .60, .65, .70), 7: (.45, .55, .60, .65, .70)}


def U_ext(U, T):
    if T in U:
        return U[T]
    return U[13] + 1.5 * (T - 13)


def tree_table():
    print("\nstatic trees (prose), N draft nodes, T = N+1 rows; U extrapolated +1.5/row beyond T=13 (sequential-token union,"
          " conservative for sibling nodes)")
    print("| drafter | N | E | max depth | cycle ms | ideal | x0.85 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, h, md, drf in (("MTP (prose all)", H_MTP_PROSE, 4, None),
                             ("DFlash2 lattice (prose all)", H_DF2_PROSE, 7, df2_draft_ms()),
                             ("DFlash2 lattice (prose_en)", H_DF2_PROSE_EN, 7, df2_draft_ms())):
        best = None
        for N in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24):
            E, dmax = best_tree(h, md, N)
            T = N + 1
            U = {t: U_ext(U_PROSE, t) for t in range(1, T + 1)}
            d = drf if drf is not None else 0.11 + 0.09 * (dmax - 1) + 0.01 * N
            c = verify_ms(T, U) + d
            print(f"| {name} | {N} | {E:.2f} | {dmax} | {c:.2f} | {tps(E, c):.0f} | {0.85 * tps(E, c):.0f} |")


if __name__ == "__main__":
    tree_table()
