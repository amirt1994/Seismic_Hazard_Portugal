# -*- coding: utf-8 -*-
"""TEST DATASET 2: the Kotha-shape revised EXSIM datasets (test_kotha_shape_Mw6/data, i.e. the data behind Taherian 2025) with the
attenuation rate beyond the LAST distance hinge reduced by 50 % for every row with Mw > 6.0 (Mw <= 6 rows untouched).

Path model of the simulations (Table 3-1): A(R,f) = G(R) * exp(-pi f R / (Q(f) beta)), beta = 3.5 km/s
  inland : n = -1.1 (R<=70), +0.2 (70<R<=100), -1.57 (R>100) ; Q = max(500, 120 f^0.93)
  offshore: n = -1.1 (R<=115), -1.5 (R>115)                     ; Q = max(800, 165 f^1.07)
Only the last hinge is changed: for R > R_h (inland 100 km, offshore 115 km) the effective attenuation rate d lnA / d lnR is halved at every
frequency, d lnA'/d lnR = ALPHA * d lnA/d lnR with ALPHA = 0.5, i.e.
    A'(R,f) = A(R_h,f) * [A(R,f)/A(R_h,f)]**ALPHA     ->    F(R,f) = A'/A = [A(R_h,f)/A(R,f)]**(1-ALPHA)
    A(R)/A(R_h) = (R/R_h)**n_last * exp(-pi f (R-R_h) / (Q(f) beta))
F = 1 at R_h (continuous). Every f=... column is multiplied by F(R_eff, f) with f taken from its name; PGA uses f_eff = 50 Hz, PGV f_eff = 1 Hz.
R_eff = sqrt(Rjb^2 + 10^2) (the files have no hypocentral distance; the 'Depth' column is stale). Duration and kappa are unchanged."""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), 'test_kotha_shape_Mw6', 'data')
OUT = os.path.join(HERE, 'data')
FREQ_COLS = ['f=0.25', 'f=0.32', 'f=0.5', 'f=0.67', 'f=0.8', 'f=1', 'f=1.3', 'f=1.6', 'f=2', 'f=2.5',
             'f=4', 'f=5', 'f=8', 'f=10', 'f=15', 'f=20', 'f=25', 'f=50']
BETA, ALPHA, MW_MIN, H_EFF, F_PGA, F_PGV = 3.5, 0.5, 6.0, 10.0, 50.0, 1.0
REG = {'inland': dict(Rh=100.0, n=-1.57, Q=lambda f: np.maximum(500.0, 120.0 * f ** 0.93)),
       'offshore': dict(Rh=115.0, n=-1.5, Q=lambda f: np.maximum(800.0, 165.0 * f ** 1.07))}


def factor(R, f, p):
    """F(R,f) for R > R_h, 1 otherwise."""
    Rr = np.maximum(R, p['Rh'])
    lnA = p['n'] * np.log(Rr / p['Rh']) - np.pi * f * (Rr - p['Rh']) / (p['Q'](f) * BETA)      # ln[A(R)/A(R_h)] (<= 0)
    return np.exp(-(1.0 - ALPHA) * lnA)


rows = []
for key, p in REG.items():
    df = pd.read_csv(os.path.join(SRC, f'{key}_rock_avg_kothashape_Mw6.csv.gz'))
    orig = df.copy()
    big = (df['Mw'] > MW_MIN + 1e-6).values
    R = np.sqrt(df.loc[big, 'Rjb'].values.astype(float) ** 2 + H_EFF ** 2)
    for col in FREQ_COLS + ['PGA', 'PGV']:
        f = F_PGA if col == 'PGA' else (F_PGV if col == 'PGV' else float(col.split('=')[1]))
        df.loc[big, col] = (df.loc[big, col].values.astype(float) * factor(R, f, p)).astype(df[col].dtype)
    assert (df.loc[~big].values == orig.loc[~big].values).all(), 'rows with Mw <= 6 changed'
    df.to_csv(os.path.join(OUT, f'{key}_rock_avg_kothashape_atten50_Mw6.csv.gz'), index=False, compression='gzip')
    far = big & (df['Rjb'].values > p['Rh'])
    print(f"[{key}] rows {len(df):,}; Mw > 6: {int(big.sum()):,}; of which Rjb > R_h={p['Rh']:.0f} km (changed): {int(far.sum()):,}\n"
          f"    median ln(new/old) over changed rows for PGA, f=1, f=10, f=25 Hz: " +
          ", ".join(f"{c}: {np.median(np.log(df.loc[far, c].values / orig.loc[far, c].values)):+.2f}" for c in ('PGA', 'f=1', 'f=10', 'f=25')) +
          f"; max PGA factor {np.max(df.loc[far, 'PGA'].values / orig.loc[far, 'PGA'].values):.1f}", flush=True)
