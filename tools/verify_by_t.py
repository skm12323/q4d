#!/usr/bin/env python3
"""Summarize the timed q4d_spec launch from each per-prompt Q4D_SPEC_LOG."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    by_t = defaultdict(list)
    for path in parser.parse_args().logs:
        launch = []
        for line in path.read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "0":
                launch.clear()  # q4d_spec appends the timed launch after warmup
            launch.append((int(fields[fields.index("T") + 1]),
                           float(fields[fields.index("verify_us") + 1])))
        for rows, elapsed in launch:
            by_t[rows].append(elapsed)

    print(" T  cycles  median_us  delta_vs_T-1_us")
    medians = {t: median(samples) for t, samples in by_t.items()}
    for t in sorted(by_t):
        delta = f"{medians[t] - medians[t-1]:.1f}" if t - 1 in medians else "-"
        print(f"{t:2}  {len(by_t[t]):6}  {medians[t]:9.1f}  {delta:>15}")


if __name__ == "__main__":
    main()
