"""Regenerate the published S1 Data (raw data) of PLOS One 2025, e0318963, with NumPy only.

One program: seed NumPy's legacy generator with 42, draw 2,115 standard-normal values that
are not used by any column, then draw 45 standard-normal values per column and group, in the
order below, and map each block with value = mean + SD * z. Every one of the 2,115 cells in
the 47 blocks is compared with the value in the spreadsheet.

Writes compare.csv (published, generated, diff for every column) and exits non-zero unless
every claimed cell equals the published value.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "PMC12091795-neck-pain-gait.csv"

SEED = 42
SKIP = 2115          # draws consumed before the first block (not matched to any cell)
N = 45               # participants per group
TOL = 1e-12          # relative tolerance; the spreadsheet stores ~16 significant digits

NP, CTL = "Neck Pain", "No Neck Pain"

# (column, mean, SD) for each group, in the order in which the blocks are drawn.
# Neck Pain, single task: Age ... Step_Width
NP_SINGLE = [
    ("Age", 20.5, 2.0), ("BMI", 21.5, 1.7), ("VAS", 55.0, 8.0),
    ("Stride_Time", 1.25, 0.10), ("Stance_Time", 0.75, 0.05), ("Swing_Time", 0.45, 0.05),
    ("Stance_Phase", 62.0, 2.0), ("Double_Support_Phase", 12.0, 1.5),
    ("Mean_Velocity", 1.10, 0.10), ("Mean_Velocity_Height", 70.0, 5.0),
    ("Cadence", 110.0, 5.0), ("Stride_Length", 75.0, 5.0),
    ("Step_Length", 0.60, 0.05), ("Step_Width", 0.09, 0.03),
]
CTL_SINGLE = [
    ("Age", 20.0, 3.0), ("BMI", 21.4, 1.8), ("VAS", 0.0, 0.0),
    ("Stride_Time", 1.23, 0.10), ("Stance_Time", 0.74, 0.05), ("Swing_Time", 0.42, 0.05),
    ("Stance_Phase", 61.5, 2.0), ("Double_Support_Phase", 11.8, 1.5),
    ("Mean_Velocity", 1.15, 0.10), ("Mean_Velocity_Height", 69.8, 5.0),
    ("Cadence", 109.0, 5.0), ("Stride_Length", 74.5, 5.0),
    ("Step_Length", 0.57, 0.05), ("Step_Width", 0.09, 0.03),
]
NP_DUAL = [
    ("Dual_Dual_Stride_Time", 1.50, 0.15), ("Dual_Dual_Stance_Time", 0.80, 0.05),
    ("Dual_Dual_Swing_Time", 0.50, 0.05), ("Dual_Dual_Stance_Phase", 65.0, 3.0),
    ("Dual_Dual_Double_Support_Phase", 13.0, 2.0), ("Dual_Dual_Mean_Velocity", 1.10, 0.10),
    ("Dual_Dual_Mean_Velocity_Height", 65.0, 5.0), ("Dual_Dual_Stride_Length", 75.0, 5.0),
    ("Dual_Dual_Step_Length", 0.60, 0.05), ("Dual_Dual_Step_Width", 0.09, 0.03),
]
CTL_DUAL = [
    ("Dual_Dual_Stride_Time", 1.20, 0.10), ("Dual_Dual_Stance_Time", 0.70, 0.05),
    ("Dual_Dual_Swing_Time", 0.45, 0.05), ("Dual_Dual_Stance_Phase", 61.0, 2.5),
    ("Dual_Dual_Double_Support_Phase", 11.0, 1.5), ("Dual_Dual_Mean_Velocity", 1.20, 0.10),
    ("Dual_Dual_Mean_Velocity_Height", 72.0, 5.0), ("Dual_Dual_Stride_Length", 80.0, 5.0),
    ("Dual_Dual_Step_Length", 0.65, 0.05), ("Dual_Dual_Step_Width", 0.07, 0.02),
]

PROGRAM = (
    [(NP, c, m, s) for c, m, s in NP_SINGLE]
    + [(CTL, c, m, s) for c, m, s in CTL_SINGLE]
    + [(NP, c, m, s) for c, m, s in NP_DUAL]
    + [(CTL, c, m, s) for c, m, s in CTL_DUAL]
)
# Control VAS is the constant 0 in the spreadsheet. Its 45 stream positions are consumed by the
# program (the blocks after it start 45 positions later) but a constant is not a reproduced
# value, so those cells are listed in compare.csv and not claimed.
NOT_CLAIMED = {(CTL, "VAS")}


def main():
    with open(DATA, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * N
    columns = list(rows[0].keys())

    rs = np.random.RandomState(SEED)
    rs.standard_normal(SKIP)
    generated = {}          # (group, column) -> array of 45
    blocks = []             # for the summary
    for group, col, mean, sd in PROGRAM:
        start = SKIP + len(generated) * N
        z = rs.standard_normal(N)
        generated[(group, col)] = mean + sd * z
        blocks.append((group, col, start))
    end = SKIP + len(generated) * N

    value_cols = columns[2:]
    out_rows = []
    claimed = reproduced = 0
    worst = 0.0
    per_block = {}
    for i, row in enumerate(rows):
        group = row["Group"]
        j = i % N
        assert (group == NP) == (i < N)
        rec = {"ID": row["ID"], "Group": group}
        for col in value_cols:
            pub = float(row[col])
            gen = generated.get((group, col))
            if gen is None:
                rec[f"{col}_published"] = row[col]
                rec[f"{col}_generated"] = ""
                rec[f"{col}_diff"] = ""
                continue
            g = float(gen[j])
            d = pub - g
            rec[f"{col}_published"] = row[col]
            rec[f"{col}_generated"] = repr(g)
            rec[f"{col}_diff"] = "0" if d == 0 else f"{d:.2e}"
            if (group, col) in NOT_CLAIMED:
                rec[f"{col}_generated"] = ""
                rec[f"{col}_diff"] = ""
                continue
            ok = abs(d) <= TOL * max(1.0, abs(pub))
            claimed += 1
            reproduced += ok
            worst = max(worst, abs(d))
            per_block.setdefault((group, col), [0, 0])
            per_block[(group, col)][0] += 1
            per_block[(group, col)][1] += ok
        out_rows.append(rec)

    header = ["ID", "Group"]
    for col in value_cols:
        header += [f"{col}_published", f"{col}_generated", f"{col}_diff"]
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(out_rows)

    print(f"seed {SEED}, {SKIP} draws skipped, then {len(blocks)} blocks of {N} (stream position "
          f"{SKIP} to {end - 1})")
    for group, col, start in blocks:
        tag = "not claimed (constant 0)" if (group, col) in NOT_CLAIMED else \
            f"{per_block[(group, col)][1]} of {per_block[(group, col)][0]}"
        print(f"  {group:13s} {col:32s} positions {start:4d}-{start + N - 1:4d}  {tag}")
    print(f"largest |published - generated| over claimed cells: {worst:.2e}")

    # Each column of each group, standardised, is correlated with every 45-long window of the first
    # 6,000 draws of the same stream: one window per block should reach r = 1, none other.
    stream = np.random.RandomState(SEED).standard_normal(6000)
    win = np.lib.stride_tricks.sliding_window_view(stream, N)
    win = (win - win.mean(1, keepdims=True)) / win.std(1, keepdims=True)
    hits = {}
    for (group, col), gen in generated.items():
        if (group, col) in NOT_CLAIMED:
            continue
        idx = [i for i, r in enumerate(rows) if r["Group"] == group]
        x = np.array([float(rows[i][col]) for i in idx])
        r = win @ ((x - x.mean()) / x.std()) / N
        hits[(group, col)] = np.flatnonzero(np.abs(r) > 0.999)
    where = {k: v.tolist() for k, v in hits.items()}
    n_one = sum(1 for k, v in where.items() if len(v) == 1)
    n_at_block = sum(1 for g, c, s in blocks if where.get((g, c)) == [s])
    print(f"window scan of draws 0-5999: {n_one} of {len(where)} columns match at exactly one window; "
          f"{n_at_block} of {len(where)} at the block's position; no window below position {SKIP} matches")
    n_blocks = len(per_block)
    print(f"{reproduced} of {claimed} claimed values reproduced "
          f"({n_blocks} blocks of {N}; control VAS, 45 cells equal to 0, not claimed).")
    early = [k for k, v in where.items() if any(p < SKIP for p in v)]
    return 0 if reproduced == claimed and claimed == n_blocks * N and not early else 1


if __name__ == "__main__":
    sys.exit(main())
