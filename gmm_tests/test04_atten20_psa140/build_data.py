# -*- coding: utf-8 -*-
"""TEST DATASET 4 (Mw > 6 rows only; Mw <= 6 untouched): Kotha-shape revised EXSIM data (test_kotha_shape_Mw6/data = data behind Taherian 2025) with
 (1) the attenuation rate beyond the LAST geometrical-spreading hinge reduced by 20 % (frequency dependent: slope + Q term), and
 (2) the PSA/PGA ratios increased by 40 % (PGA unchanged), tapering to 0 between 10 and 50 Hz so that PSA joins PGA smoothly.

(1) Path term of Table 3-1 (beta 3.5 km/s): A(R,f) = R^n exp(-pi f R / (Q(f) beta)); inland n = -1.57 beyond R_h = 100 km, Q = max(500, 120 f^0.93);
    offshore n = -1.5 beyond R_h = 115 km, Q = max(800, 165 f^1.07). New effective rate = (1 - 0.2) x old for R > R_h:
    A'(R) = A(R_h) [A(R)/A(R_h)]^0.8  ->  F(R,f) = [A(R_h,f)/A(R,f)]^0.2, F = 1 at R_h. R = sqrt(Rjb^2 + 10^2). PGA: f_eff = 50 Hz, PGV: 1 Hz.
(2) every f=... column x (1 + 0.40 w(f)), w = 1 for f <= 10 Hz, w = ln(50/f)/ln(50/10) for 10 < f < 50 (so w(50 Hz) = 0, i.e. SA(0.02 s) = PGA-consistent);
    the same factor for all periods <= 0.1 s side and below => a smooth, uniform lift of the PSA curve. PGA and PGV not changed by (2)."""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), 'test_kotha_shape_Mw6', 'data'); OUT = os.path.join(HERE, 'data')
FREQ_COLS = ['f=0.25', 'f=0.32', 'f=0.5', 'f=0.67', 'f=0.8', 'f=1', 'f=1.3', 'f=1.6', 'f=2', 'f=2.5',
             'f=4', 'f=5', 'f=8', 'f=10', 'f=15', 'f=20', 'f=25', 'f=50']
BETA, REDUCTION, RATIO_UP, MW_MIN, H_EFF, F_PGA, F_PGV = 3.5, 0.20, 0.40, 6.0, 10.0, 50.0, 1.0
REG = {'inland': dict(Rh=100.0, n=-1.57, Q=lambda f: np.maximum(500.0, 120.0 * f ** 0.93)),
       'offshore': dict(Rh=115.0, n=-1.5, Q=lambda f: np.maximum(800.0, 165.0 * f ** 1.07))}


def att_factor(R, f, p):
    Rr = np.maximum(R, p['Rh'])
    lnA = p['n'] * np.log(Rr / p['Rh']) - np.pi * f * (Rr - p['Rh']) / (p['Q'](f) * BETA)     # ln[A(R)/A(R_h)] <= 0
    return np.exp(-REDUCTION * lnA)


def ratio_factor(f):
    w = 1.0 if f <= 10.0 else np.log(50.0 / f) / np.log(5.0)
    return 1.0 + RATIO_UP * w


for key, p in REG.items():
    df = pd.read_csv(os.path.join(SRC, f'{key}_rock_avg_kothashape_Mw6.csv.gz')); orig = df.copy()
    big = (df['Mw'] > MW_MIN + 1e-6).values
    R = np.sqrt(df.loc[big, 'Rjb'].values.astype(float) ** 2 + H_EFF ** 2)
    for col in FREQ_COLS + ['PGA', 'PGV']:
        f = F_PGA if col == 'PGA' else (F_PGV if col == 'PGV' else float(col.split('=')[1]))
        fac = att_factor(R, f, p) * (ratio_factor(f) if col in FREQ_COLS else 1.0)
        df.loc[big, col] = (df.loc[big, col].values.astype(float) * fac).astype(df[col].dtype)
    assert (df.loc[~big].values == orig.loc[~big].values).all(), 'rows with Mw <= 6 changed'
    df.to_csv(os.path.join(OUT, f'{key}_rock_avg_kothashape_atten20_psa140_Mw6.csv.gz'), index=False, compression='gzip')
    far = big & (df['Rjb'].values > p['Rh'])
    near = big & ~far
    print(f"[{key}] rows {len(df):,}; Mw > 6: {int(big.sum()):,}; attenuation changed (Rjb > {p['Rh']:.0f} km): {int(far.sum()):,}\n"
          f"    near rows (only PSA lift): median ln(new/old) f=1: {np.median(np.log(df.loc[near,'f=1'].values/orig.loc[near,'f=1'].values)):+.3f}, f=10: "
          f"{np.median(np.log(df.loc[near,'f=10'].values/orig.loc[near,'f=10'].values)):+.3f}, f=25: {np.median(np.log(df.loc[near,'f=25'].values/orig.loc[near,'f=25'].values)):+.3f}, "
          f"f=50: {np.median(np.log(df.loc[near,'f=50'].values/orig.loc[near,'f=50'].values)):+.3f}, PGA: {np.median(np.log(df.loc[near,'PGA'].values/orig.loc[near,'PGA'].values)):+.3f}\n"
          f"    far rows median ln(new/old) PGA: {np.median(np.log(df.loc[far,'PGA'].values/orig.loc[far,'PGA'].values)):+.2f}, f=1: {np.median(np.log(df.loc[far,'f=1'].values/orig.loc[far,'f=1'].values)):+.2f}, "
          f"f=10: {np.median(np.log(df.loc[far,'f=10'].values/orig.loc[far,'f=10'].values)):+.2f}; PSA(0.1 s)/PGA median ratio (Mw>6) old -> new: "
          f"{np.median(orig.loc[big,'f=10'].values/orig.loc[big,'PGA'].values):.2f} -> {np.median(df.loc[big,'f=10'].values/df.loc[big,'PGA'].values):.2f}", flush=True)
