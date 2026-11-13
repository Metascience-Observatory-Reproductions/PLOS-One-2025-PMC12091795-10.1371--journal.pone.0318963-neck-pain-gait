"""Consistency checks on S1 Data and the paper's Tables 1-5. No random-number generator is used here.

Each check prints its numbers; README.md quotes them. The printed values below are transcribed
from the article's Tables 1-5 (Europe PMC JATS XML, "Mean +/- SD" cells as printed).
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay  # only for the block parameters (mean, SD) listed in replay.PROGRAM

N = 45

# column -> {table, np: (mean, sd), ctl: (mean, sd), ci_np, ci_ctl, d, p}; strings as printed
PRINTED = {'Age': {'table': 1,
         'np': ['20.50', '2.0'],
         'ctl': ['20.00', '3.0'],
         'ci_np': None,
         'ci_ctl': None,
         'd': '0.67',
         'p': '0.30'},
 'BMI': {'table': 1,
         'np': ['21.50', '1.7'],
         'ctl': ['21.40', '1.8'],
         'ci_np': None,
         'ci_ctl': None,
         'd': '0.60',
         'p': '0.60'},
 'VAS': {'table': 1, 'np': ['55', '8'], 'ctl': ['0', None], 'ci_np': None, 'ci_ctl': None, 'd': '', 'p': ''},
 'Stride_Time': {'table': 2,
                 'np': ['1.25', '0.10'],
                 'ctl': ['1.23', '0.10'],
                 'ci_np': '[1.22, 1.28]',
                 'ci_ctl': '[1.20, 1.26]',
                 'd': '0.20',
                 'p': '0.15'},
 'Stance_Time': {'table': 2,
                 'np': ['0.75', '0.05'],
                 'ctl': ['0.74', '0.05'],
                 'ci_np': '[0.73, 0.77]',
                 'ci_ctl': '[0.72, 0.76]',
                 'd': '0.25',
                 'p': '0.10'},
 'Swing_Time': {'table': 2,
                'np': ['0.45', '0.05'],
                'ctl': ['0.42', '0.05'],
                'ci_np': '[0.43, 0.47]',
                'ci_ctl': '[0.40, 0.44]',
                'd': '0.60',
                'p': '< 0.001'},
 'Stance_Phase': {'table': 2,
                  'np': ['62.0', '2.0'],
                  'ctl': ['61.5', '2.0'],
                  'ci_np': '[61.3, 62.7]',
                  'ci_ctl': '[60.8, 62.2]',
                  'd': '0.30',
                  'p': '0.05'},
 'Double_Support_Phase': {'table': 2,
                          'np': ['12.0', '1.5'],
                          'ctl': ['11.8', '1.5'],
                          'ci_np': '[11.5, 12.5]',
                          'ci_ctl': '[11.3, 12.3]',
                          'd': '0.15',
                          'p': '0.20'},
 'Mean_Velocity': {'table': 2,
                   'np': ['1.10', '0.10'],
                   'ctl': ['1.15', '0.10'],
                   'ci_np': '[1.07, 1.13]',
                   'ci_ctl': '[1.12, 1.18]',
                   'd': '0.40',
                   'p': '0.02'},
 'Mean_Velocity_Height': {'table': 2,
                          'np': ['70.0', '5.0'],
                          'ctl': ['69.8', '5.0'],
                          'ci_np': '[68.5, 71.5]',
                          'ci_ctl': '[68.3, 71.3]',
                          'd': '0.10',
                          'p': '0.50'},
 'Cadence': {'table': 2,
             'np': ['110.0', '5.0'],
             'ctl': ['109.0', '5.0'],
             'ci_np': '[108.5, 111.5]',
             'ci_ctl': '[107.5, 110.5]',
             'd': '0.20',
             'p': '0.15'},
 'Stride_Length': {'table': 2,
                   'np': ['75.0', '5.0'],
                   'ctl': ['74.5', '5.0'],
                   'ci_np': '[73.5, 76.5]',
                   'ci_ctl': '[73.0, 76.0]',
                   'd': '0.15',
                   'p': '0.20'},
 'Step_Length': {'table': 2,
                 'np': ['0.60', '0.05'],
                 'ctl': ['0.57', '0.05'],
                 'ci_np': '[0.58, 0.62]',
                 'ci_ctl': '[0.55, 0.59]',
                 'd': '0.60',
                 'p': '< 0.001'},
 'Step_Width': {'table': 2,
                'np': ['0.09', '0.03'],
                'ctl': ['0.09', '0.03'],
                'ci_np': '[0.08, 0.10]',
                'ci_ctl': '[0.08, 0.10]',
                'd': '0.10',
                'p': '0.50'},
 'Dual_Dual_Stride_Time': {'table': 3,
                           'np': ['1.50', '0.15'],
                           'ctl': ['1.20', '0.10'],
                           'ci_np': '[1.45, 1.55]',
                           'ci_ctl': '[1.17, 1.23]',
                           'd': '0.80',
                           'p': '< 0.001'},
 'Dual_Dual_Stance_Time': {'table': 3,
                           'np': ['0.80', '0.05'],
                           'ctl': ['0.70', '0.05'],
                           'ci_np': '[0.78, 0.82]',
                           'ci_ctl': '[0.68, 0.72]',
                           'd': '1.14',
                           'p': '< 0.001'},
 'Dual_Dual_Swing_Time': {'table': 3,
                          'np': ['0.50', '0.05'],
                          'ctl': ['0.45', '0.05'],
                          'ci_np': '[0.48, 0.52]',
                          'ci_ctl': '[0.43, 0.47]',
                          'd': '0.80',
                          'p': '< 0.001'},
 'Dual_Dual_Stance_Phase': {'table': 3,
                            'np': ['65.0', '3.0'],
                            'ctl': ['61.0', '2.5'],
                            'ci_np': '[64.1, 65.9]',
                            'ci_ctl': '[60.3, 61.7]',
                            'd': '0.80',
                            'p': '0.01'},
 'Dual_Dual_Double_Support_Phase': {'table': 3,
                                    'np': ['13.0', '2.0'],
                                    'ctl': ['11.0', '1.5'],
                                    'ci_np': '[12.4, 13.6]',
                                    'ci_ctl': '[10.5, 11.5]',
                                    'd': '0.80',
                                    'p': '< 0.001'},
 'Dual_Dual_Mean_Velocity': {'table': 3,
                             'np': ['1.10', '0.10'],
                             'ctl': ['1.20', '0.10'],
                             'ci_np': '[1.07, 1.13]',
                             'ci_ctl': '[1.17, 1.23]',
                             'd': '0.80',
                             'p': '< 0.001'},
 'Dual_Dual_Mean_Velocity_Height': {'table': 3,
                                    'np': ['65.0', '5.0'],
                                    'ctl': ['72.0', '5.0'],
                                    'ci_np': '[63.5, 66.5]',
                                    'ci_ctl': '[70.5, 73.5]',
                                    'd': '0.80',
                                    'p': '< 0.001'},
 'Dual_Dual_Cadence': {'table': 3,
                       'np': ['110.0', '5.0'],
                       'ctl': ['105.0', '5.0'],
                       'ci_np': '[108.5, 111.5]',
                       'ci_ctl': '[103.5, 106.5]',
                       'd': '0.60',
                       'p': '0.30'},
 'Dual_Dual_Stride_Length': {'table': 3,
                             'np': ['75.0', '5.0'],
                             'ctl': ['80.0', '5.0'],
                             'ci_np': '[73.5, 76.5]',
                             'ci_ctl': '[78.5, 81.5]',
                             'd': '1.00',
                             'p': '< 0.001'},
 'Dual_Dual_Step_Length': {'table': 3,
                           'np': ['0.60', '0.05'],
                           'ctl': ['0.65', '0.05'],
                           'ci_np': '[0.58, 0.62]',
                           'ci_ctl': '[0.63, 0.67]',
                           'd': '1.10',
                           'p': '< 0.001'},
 'Dual_Dual_Step_Width': {'table': 3,
                          'np': ['0.09', '0.03'],
                          'ctl': ['0.07', '0.02'],
                          'ci_np': '[0.08, 0.10]',
                          'ci_ctl': '[0.06, 0.08]',
                          'd': '0.60',
                          'p': '< 0.001'}}

# Table 4 (cognitive cost, %), one entry per row pair
TABLE4 = [{'label': 'CC Stride time',
  'col': 'Stride_Time',
  'np': ['25.79', '5.95'],
  'ctl': ['5.19', '3.50'],
  'ci_np': '[23.99, 27.59]',
  'ci_ctl': '[4.19, 6.19]',
  'd': '0.87',
  'p': '< 0.001'},
 {'label': 'CC Stance time',
  'col': 'Stance_Time',
  'np': ['8.43', '4.00'],
  'ctl': ['-6.75', '3.75'],
  'ci_np': '[7.43, 9.43]',
  'ci_ctl': '[-7.75, -5.75]',
  'd': '0.89',
  'p': '< 0.001'},
 {'label': 'CC Swing time',
  'col': 'Swing_Time',
  'np': ['2.78', '3.00'],
  'ctl': ['15.03', '4.68'],
  'ci_np': '[2.08, 3.48]',
  'ci_ctl': '[13.53, 16.53]',
  'd': '-0.72',
  'p': '< 0.001'},
 {'label': 'CC Stance phase',
  'col': 'Stance_Phase',
  'np': ['8.49', '3.19'],
  'ctl': ['1.40', '3.00'],
  'ci_np': '[7.49, 9.49]',
  'ci_ctl': '[0.70, 2.10]',
  'd': '0.64',
  'p': '0.01'},
 {'label': 'CC Double support phase',
  'col': 'Double_Support_Phase',
  'np': ['19.87', '5.69'],
  'ctl': ['1.11', '5.00'],
  'ci_np': '[18.07, 21.67]',
  'ci_ctl': '[-0.39, 2.61]',
  'd': '0.66',
  'p': '0.01'},
 {'label': 'CC Mean velocity',
  'col': 'Mean_Velocity',
  'np': ['12.36', '6.45'],
  'ctl': ['6.85', '4.00'],
  'ci_np': '[10.36, 14.36]',
  'ci_ctl': '[5.85, 7.85]',
  'd': '-0.75',
  'p': '0.02'},
 {'label': 'CC Mean velocity height',
  'col': 'Mean_Velocity_Height',
  'np': ['13.34', '4.90'],
  'ctl': ['3.18', '4.00'],
  'ci_np': '[11.84, 14.84]',
  'ci_ctl': '[2.18, 4.18]',
  'd': '-0.80',
  'p': '< 0.001'},
 {'label': 'CC Cadence',
  'col': 'Cadence',
  'np': ['4.49', '4.00'],
  'ctl': ['1.46', '4.00'],
  'ci_np': '[3.49, 5.49]',
  'ci_ctl': '[0.46, 2.46]',
  'd': '-0.30',
  'p': '< 0.001'},
 {'label': 'CC Stride length',
  'col': 'Stride_Length',
  'np': ['6.84', '4.00'],
  'ctl': ['2.41', '4.00'],
  'ci_np': '[5.84, 7.84]',
  'ci_ctl': '[1.41, 3.41]',
  'd': '-0.81',
  'p': '0.01'},
 {'label': 'CC Step length',
  'col': 'Step_Length',
  'np': ['9.98', '5.00'],
  'ctl': ['4.39', '4.00'],
  'ci_np': '[8.48, 11.48]',
  'ci_ctl': '[3.39, 5.39]',
  'd': '-1.13',
  'p': '0.01'},
 {'label': 'CC Step width avg',
  'col': 'Step_Width',
  'np': ['12.43', '4.90'],
  'ctl': ['9.91', '5.00'],
  'ci_np': '[10.93, 13.93]',
  'ci_ctl': '[8.41, 11.41]',
  'd': '0.49',
  'p': '0.01'}]

# Table 5 (Spearman r between pain intensity and dual-task parameters): label, r, p
TABLE5 = [['Stride time (s)', '-0.68', '< 0.001'],
 ['Stance Time (s)', '-0.56', '< 0.001'],
 ['Swing Time (s)', '0.31', '< 0.001'],
 ['Stance Phase (%)', '-0.56', '< 0.001'],
 ['Swing Phase (%)', '0.53', '< 0.001'],
 ['Single Support Phase (%)', '0.40', '< 0.001'],
 ['Double Support Phase (%)', '-0.55', '< 0.001'],
 ['Mean Velocity (m/s)', '0.28', '< 0.001'],
 ['Mean Velocity (%height/s)', '0.49', '< 0.001'],
 ['Cadence (steps/min)', '0.20', '< 0.001'],
 ['Stride Length (%height)', '0.39', '< 0.001'],
 ['Step Length (m)', '0.60', '< 0.001'],
 ['Step Width (m)', '-0.40', '< 0.001']]

# Table 5 label -> dual-task column in S1 Data (swing phase and single support phase are not in S1 Data)
T5_COL = {
    "Stride time (s)": "Dual_Dual_Stride_Time", "Stance Time (s)": "Dual_Dual_Stance_Time",
    "Swing Time (s)": "Dual_Dual_Swing_Time", "Stance Phase (%)": "Dual_Dual_Stance_Phase",
    "Double Support Phase (%)": "Dual_Dual_Double_Support_Phase",
    "Mean Velocity (m/s)": "Dual_Dual_Mean_Velocity",
    "Mean Velocity (%height/s)": "Dual_Dual_Mean_Velocity_Height",
    "Stride Length (%height)": "Dual_Dual_Stride_Length", "Step Length (m)": "Dual_Dual_Step_Length",
    "Step Width (m)": "Dual_Dual_Step_Width",
}
NP, CTL = "Neck Pain", "No Neck Pain"


def load():
    with open(HERE / "PMC12091795-neck-pain-gait.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    data = {c: np.array([float(r[c]) for r in rows]) for c in cols if c not in ("Group",)}
    grp = np.array([r["Group"] for r in rows])
    return rows, cols, data, grp


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def within(x, printed, tol_units):
    """|x - printed| <= tol_units of the last printed digit."""
    return abs(x - float(printed)) <= tol_units * 10.0 ** -decimals(printed) + 1e-12


def ci_from(m, sd):
    h = 1.96 * sd / math.sqrt(N)
    return m - h, m + h


def parse_ci(s):
    a, b = s.strip("[]").split(",")
    return a.strip(), b.strip()


def pooled_d(m1, s1, m2, s2):
    sp = math.sqrt((s1 ** 2 + s2 ** 2) / 2)
    return (m1 - m2) / sp


def main():
    rows, cols, data, grp = load()
    np_m, ct_m = grp == NP, grp == CTL
    print(f"S1 Data: {len(rows)} rows ({np_m.sum()} {NP}, {ct_m.sum()} {CTL}), {len(cols)} columns")
    print(f"IDs are 1..{len(rows)} in order: {list(data['ID'].astype(int)) == list(range(1, len(rows) + 1))}")
    print(f"rows 1-45 are {NP}, rows 46-90 are {CTL}: "
          f"{bool(np_m[:45].all() and ct_m[45:].all())}")

    # 1. generator parameters in replay.py versus the printed Mean +/- SD
    print("\n1. Block parameters used by replay.py against the printed 'Mean +/- SD' (Tables 1-3)")
    n_ok = n_all = 0
    for group, col, mean, sd in replay.PROGRAM:
        key = "np" if group == NP else "ctl"
        pm, ps = PRINTED[col][key]
        ok = within(mean, pm, 0.5) and (ps is None or within(sd, ps, 0.5)) and (ps is not None or sd == 0)
        n_all += 1
        n_ok += ok
        if not ok:
            print(f"   MISMATCH {group} {col}: replay {mean} +/- {sd}, printed {pm} +/- {ps}")
    print(f"   {n_ok} of {n_all} block parameters equal the printed mean and SD")

    # 2. sample mean and SD in S1 Data versus the printed Mean +/- SD
    print("\n2. Mean and SD recomputed from S1 Data against the printed 'Mean +/- SD' (n = 45)")
    mean_ok = sd_ok = n = 0
    worst = []
    for col, p in PRINTED.items():
        if col not in data:
            continue
        for key, mask in (("np", np_m), ("ctl", ct_m)):
            pm, ps = p[key]
            if ps is None:
                continue
            x = data[col][mask]
            n += 1
            m_ok = within(x.mean(), pm, 0.5)
            s_ok = within(x.std(ddof=1), ps, 0.5)
            mean_ok += m_ok
            sd_ok += s_ok
            worst.append((abs(x.mean() - float(pm)) / float(ps), col, key, x.mean(), x.std(ddof=1), pm, ps))
    print(f"   sample mean equals printed mean at the printed precision in {mean_ok} of {n} group entries")
    print(f"   sample SD equals printed SD at the printed precision in {sd_ok} of {n} group entries")
    worst.sort(reverse=True)
    print("   largest differences in SD units of the printed SD (col, group, sample mean, sample SD, printed):")
    for w in worst[:3]:
        print(f"     {w[1]} [{w[2]}]: {w[3]:.4g} +/- {w[4]:.4g} vs {w[5]} +/- {w[6]}  ({w[0]:.2f} SD)")

    # 3. 95% CI
    print("\n3. Printed 95% CI (Tables 2-3) against mean +/- 1.96 * SD / sqrt(45)")
    c_print = c_samp = c_n = 0
    for col, p in PRINTED.items():
        if p["ci_np"] is None or col not in data:
            continue
        for key, mask, cik in (("np", np_m, "ci_np"), ("ctl", ct_m, "ci_ctl")):
            pm, ps = p[key]
            lo_p, hi_p = parse_ci(p[cik])
            lo, hi = ci_from(float(pm), float(ps))
            x = data[col][mask]
            lo_s, hi_s = ci_from(x.mean(), x.std(ddof=1))
            c_n += 1
            c_print += within(lo, lo_p, 1) and within(hi, hi_p, 1)
            c_samp += within(lo_s, lo_p, 1) and within(hi_s, hi_p, 1)
    print(f"   from the printed mean and SD, both bounds within one unit of the last printed digit: "
          f"{c_print} of {c_n}")
    print(f"   from the S1 Data sample mean and SD, same test: {c_samp} of {c_n}")

    # 4. Cohen's d and p-values
    print("\n4. Printed Cohen's d and p-values against the same statistics from the printed and the S1 Data summaries")
    d_pr = d_sm = p_pr = p_sm = k = kp = 0
    for col, p in PRINTED.items():
        (m1, s1), (m2, s2) = p["np"], p["ctl"]
        if s1 is None or s2 is None or col not in data:
            continue
        x, y = data[col][np_m], data[col][ct_m]
        k += 1
        d_print = abs(float(p["d"]))
        d_pr += abs(abs(pooled_d(float(m1), float(s1), float(m2), float(s2))) - d_print) <= 0.05
        d_sm += abs(abs(pooled_d(x.mean(), x.std(ddof=1), y.mean(), y.std(ddof=1))) - d_print) <= 0.05
        # p-value (Student's t, equal n) from the summaries
        tp = stats.ttest_ind_from_stats(float(m1), float(s1), N, float(m2), float(s2), N).pvalue
        ts = stats.ttest_ind(x, y).pvalue
        pp = p["p"].replace("<", "").strip()
        if pp:
            kp += 1
            if p["p"].startswith("<"):
                p_pr += tp < float(pp)
                p_sm += ts < float(pp)
            else:
                p_pr += abs(tp - float(pp)) <= 0.5 * 10.0 ** -decimals(pp) + 0.005
                p_sm += abs(ts - float(pp)) <= 0.5 * 10.0 ** -decimals(pp) + 0.005
    print(f"   |d| from the printed means and SDs within 0.05 of the printed d: {d_pr} of {k}")
    print(f"   |d| from the S1 Data samples within 0.05 of the printed d: {d_sm} of {k}")
    print(f"   t-test p from the printed means and SDs consistent with the printed p: {p_pr} of {kp}")
    print(f"   t-test p from the S1 Data samples consistent with the printed p: {p_sm} of {kp}")
    print("   (consistent = for '< 0.001' a smaller p; otherwise within 0.005 plus half the printed unit)")
    for col in ("Age", "Swing_Time", "Step_Length", "Dual_Dual_Stance_Phase"):
        p = PRINTED[col]
        x, y = data[col][np_m], data[col][ct_m]
        t = stats.ttest_ind(x, y)
        print(f"   e.g. {col}: printed d {p['d']}, p {p['p']}; S1 Data d {abs(pooled_d(x.mean(), x.std(ddof=1), y.mean(), y.std(ddof=1))):.2f}, "
              f"p {t.pvalue:.3g}")

    # 5. Table 4 cognitive cost
    print("\n5. Table 4 cognitive cost against dual-task cost computed per participant from S1 Data")
    print("   cost = (dual - single) / single * 100 and its sign-reversed form; best of the two per row")
    t4_n = t4_ok = 0
    for r in TABLE4:
        col = r["col"]
        if col == "Cadence":
            continue
        s, d = data[col], data["Dual_Dual_" + col]
        for key, mask in (("np", np_m), ("ctl", ct_m)):
            pm, ps = r[key]
            cc = (d[mask] - s[mask]) / s[mask] * 100
            best = min((abs(cc.mean() - float(pm)), cc.mean(), cc.std(ddof=1)),
                       (abs(-cc.mean() - float(pm)), -cc.mean(), cc.std(ddof=1)))
            t4_n += 1
            t4_ok += best[0] <= 0.5
            if col in ("Stride_Time", "Swing_Time", "Step_Length") and key in ("np", "ctl"):
                print(f"   {r['label']} [{key}]: printed {pm} +/- {ps}; S1 Data {best[1]:.2f} +/- {best[2]:.2f}")
    print(f"   group means within 0.5 percentage points of the printed mean: {t4_ok} of {t4_n} "
          "(Cadence has no dual-task column in S1 Data)")

    # 6. Table 5 correlations
    print("\n6. Table 5: Spearman correlation between pain intensity (VAS) and dual-task parameters")
    print("   S1 Data VAS is 0 in all control rows; computed in the Neck Pain group alone and in all 90 rows")
    in_np = in_all = 0
    k5 = 0
    vals = []
    for label, r, p in TABLE5:
        col = T5_COL.get(label)
        if col is None:
            continue
        k5 += 1
        r_np = stats.spearmanr(data["VAS"][np_m], data[col][np_m]).statistic
        r_all = stats.spearmanr(data["VAS"], data[col]).statistic
        in_np += abs(r_np - float(r)) <= 0.1
        in_all += abs(r_all - float(r)) <= 0.1
        vals.append((label, r, r_np, r_all))
    for label, r, r_np, r_all in vals[:4]:
        print(f"   {label}: printed {r}; Neck Pain only {r_np:+.2f}; all 90 rows {r_all:+.2f}")
    rn = [abs(v[2]) for v in vals]
    print(f"   |r| in the Neck Pain group alone ranges {min(rn):.2f} to {max(rn):.2f} over the {k5} parameters in S1 Data")
    print(f"   within 0.1 of the printed r: {in_np} of {k5} (Neck Pain only), {in_all} of {k5} (all 90 rows)")

    # 7. inclusion criteria
    print("\n7. Values against the stated inclusion criteria (age 18-24, VAS 30-70 in the Neck Pain group)")
    for key, mask, name in (("np", np_m, NP), ("ctl", ct_m, CTL)):
        a = data["Age"][mask]
        print(f"   {name}: age {a.min():.2f} to {a.max():.2f}; outside 18-24: {int(((a < 18) | (a > 24)).sum())} of {len(a)}")
    v = data["VAS"][np_m]
    print(f"   {NP}: VAS {v.min():.1f} to {v.max():.1f}; outside 30-70: {int(((v < 30) | (v > 70)).sum())} of {len(v)}")
    print(f"   {CTL}: VAS values: {sorted(set(float(v) for v in data['VAS'][ct_m]))}")
    print(f"   participants whose age is a whole number of years: {int((data['Age'] == np.round(data['Age'])).sum())} of 90")

    # 8. numeric format
    print("\n8. Numeric format of the 26 columns x 90 rows")
    vals_all = [(c, r[c]) for r in rows for c in cols[2:] if not (c == "VAS" and r["Group"] == CTL)]
    sig = [len(s.replace("-", "").replace(".", "").lstrip("0")) for _, s in vals_all]
    print(f"   non-constant cells: {len(vals_all)}; with at least 14 significant digits: {sum(x >= 14 for x in sig)}")
    short = sum(1 for _, s in vals_all if "." in s and len(s.split(".")[1]) <= 3)
    print(f"   non-constant cells with at most 3 decimals: {short}")
    print(f"   cells missing from S1 Data that the paper's tables report: Dual-task Cadence (Table 3, Table 4), "
          f"Gender, General Health Status, Sedentary hours, Tables 4-7 per-participant inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
