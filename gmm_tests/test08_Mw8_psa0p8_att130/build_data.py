# -*- coding: utf-8 -*-
"""TEST DATASET 8 (= test 6 for Mw <= 7.5; for Mw > 7.5, i.e. Mw 8.0 and 8.5, (a) SA/PGA x0.80 instead of x1.40 (same frequency taper w(f)) and (b) the attenuation rate beyond the last hinge is INCREASED by 30 % relative to the Kotha-shape data instead of reduced by 40 %), built directly from the original EXSIM rock-average files (ANN/{inland,offshore}_rock_avg.csv.gz):
  inland : rows with Mw > 5.0 (Mw 5.5, 6, 6.5 ... 8.5)      offshore : rows with Mw > 6.0 (Mw 6.5 ... 8.5)      other rows untouched (asserted).
 For the selected rows, in this order:
 (1) Kotha shape (as step 1, test_kotha_shape_Mw6): PGA, PGV unchanged; every f=... column = PGA_row * SA_Kotha(1/f;Mw,Rjb)/PGA_Kotha(Mw,Rjb)
     [KothaEtAl2020ESHM20(c3_epsilon=0), region 5, Vs30 760, hypo depth 10 km]. (Offshore: identical to the existing Kotha-shape file - asserted.)
 (2) effective attenuation rate beyond the last hinge (inland 100 km, offshore 115 km) x0.6 (40 % reduction) for Mw <= 7.5 and x1.30 for Mw > 7.5 (relative to the Kotha-shape data):
     all f=..., PGA, PGV columns x F(R,f) = [A(R_h,f)/A(R,f)]^0.4, A = R^n exp(-pi f R/(Q beta)); inland n=-1.57, Q=max(500,120 f^0.93);
     offshore n=-1.5, Q=max(800,165 f^1.07); beta 3.5 km/s, R=sqrt(Rjb^2+10^2); PGA f_eff 50 Hz, PGV f_eff 1 Hz.
 (3) PSA/PGA x1.40 for Mw <= 7.5 and x0.80 for Mw > 7.5: every f=... column x (1 + 0.40 w(f)) resp. (1 - 0.20 w(f)), w=1 for f<=10 Hz, ln(50/f)/ln(5) for 10<f<50 (w(50 Hz)=0); PGA, PGV unchanged by (3).
Run: D:/GEM_github/.conda/python.exe build_data.py"""
import os, io, contextlib
import numpy as np, pandas as pd
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.kotha_2020 import KothaEtAl2020ESHM20
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(HERE, 'data')
SRC = r"D:\My projects\my thesis\PhD\Thesis\Chapter 1\ANN-Ground-Motion-Model-for-Western-Iberia-main\ANN"
KS = os.path.join(ROOT, 'test_kotha_shape_Mw6', 'data')
FREQ_COLS = ['f=0.25', 'f=0.32', 'f=0.5', 'f=0.67', 'f=0.8', 'f=1', 'f=1.3', 'f=1.6', 'f=2', 'f=2.5',
             'f=4', 'f=5', 'f=8', 'f=10', 'f=15', 'f=20', 'f=25', 'f=50']
BETA, REDUCTION, RATIO_UP, H_EFF, F_PGA, F_PGV = 3.5, 0.40, 0.40, 10.0, 50.0, 1.0
MW_SPLIT = 7.5             # rows with Mw > MW_SPLIT use the Mw>7.5 settings below
RED_BIG, UP_BIG = -0.30, -0.20   # Mw > 7.5: attenuation 'reduction' -0.30 (= rate x1.30), SA/PGA x(1-0.20 w(f)) = x0.80
REG = {'inland': dict(mw_min=5.0, Rh=100.0, n=-1.57, Q=lambda f: np.maximum(500.0, 120.0 * f ** 0.93)),
       'offshore': dict(mw_min=6.0, Rh=115.0, n=-1.5, Q=lambda f: np.maximum(800.0, 165.0 * f ** 1.07))}
G = KothaEtAl2020ESHM20(c3_epsilon=0.0)
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'),
               ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])


def kotha_ratios(mag, rjb):
    n = len(mag); c = np.recarray((n,), dtype=DT)
    c.mag = mag; c.rjb = rjb; c.rrup = rjb; c.hypo_depth = 10.0; c.rake = -90.0
    c.vs30 = 760.0; c.vs30measured = False; c.region = 5; c.sids = np.arange(n)
    imts = [PGA()] + [SA(1.0 / float(f.split('=')[1])) for f in FREQ_COLS]
    m = np.zeros((len(imts), n)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()):
        G.compute(c, imts, m, s, t, p)
    return np.exp(m[1:] - m[0]).T


def att_factor(R, f, p, red):
    Rr = np.maximum(R, p['Rh'])
    lnA = p['n'] * np.log(Rr / p['Rh']) - np.pi * f * (Rr - p['Rh']) / (p['Q'](f) * BETA)
    return np.exp(-red * lnA)


def ratio_factor(f, up):
    w = 1.0 if f <= 10.0 else np.log(50.0 / f) / np.log(5.0)
    return 1.0 + up * w


for key, p in REG.items():
    df = pd.read_csv(os.path.join(SRC, f'{key}_rock_avg.csv.gz')); orig = df.copy()
    sel = (df['Mw'] > p['mw_min'] + 1e-6).values
    # (1) Kotha shape
    pairs = df.loc[sel, ['Mw', 'Rjb']].drop_duplicates().reset_index(drop=True)
    rat = pd.DataFrame(kotha_ratios(pairs['Mw'].values.astype(float), pairs['Rjb'].values.astype(float)), columns=FREQ_COLS)
    rat.insert(0, 'Rjb', pairs['Rjb'].values); rat.insert(0, 'Mw', pairs['Mw'].values)
    idx = df.loc[sel, ['Mw', 'Rjb']].reset_index().merge(rat, on=['Mw', 'Rjb'], how='left').set_index('index')
    assert len(idx) == sel.sum() and idx[FREQ_COLS].notna().all().all()
    pga = df.loc[sel, 'PGA'].values.astype(float)
    for f in FREQ_COLS: df.loc[sel, f] = (pga * idx[f].values).astype(df[f].dtype)
    ks = pd.read_csv(os.path.join(KS, f'{key}_rock_avg_kothashape_Mw6.csv.gz'))          # existing step-1 file (Mw > 6 only)
    m6 = (df['Mw'] > 6.0 + 1e-6).values
    assert np.allclose(df.loc[m6, FREQ_COLS].values, ks.loc[m6, FREQ_COLS].values, rtol=1e-5), 'Mw>6 Kotha shape differs from step-1 file'
    stage1 = df.copy()
    # (2) attenuation x0.5 and (3) PSA/PGA x1.5
    R = np.sqrt(df.loc[sel, 'Rjb'].values.astype(float) ** 2 + H_EFF ** 2)
    big = (df.loc[sel, 'Mw'].values > MW_SPLIT + 1e-6)
    red_row = np.where(big, RED_BIG, REDUCTION); up_row = np.where(big, UP_BIG, RATIO_UP)
    for col in FREQ_COLS + ['PGA', 'PGV']:
        f = F_PGA if col == 'PGA' else (F_PGV if col == 'PGV' else float(col.split('=')[1]))
        fac = att_factor(R, f, p, red_row) * (ratio_factor(f, up_row) if col in FREQ_COLS else 1.0)
        df.loc[sel, col] = (df.loc[sel, col].values.astype(float) * fac).astype(df[col].dtype)
    assert (df.loc[~sel].values == orig.loc[~sel].values).all(), 'unselected rows changed'
    df.to_csv(os.path.join(OUT, f'{key}_rock_avg_kothashape_test8_Mw6.csv.gz'), index=False, compression='gzip')
    far = sel & (df['Rjb'].values > p['Rh'])
    print(f"[{key}] rows {len(df):,}; modified (Mw > {p['mw_min']:g}: {sorted(df.loc[sel, 'Mw'].unique())}): {int(sel.sum()):,}; attenuation changed (Rjb > {p['Rh']:.0f} km): {int(far.sum()):,}\n"
          f"    far rows median ln(new/Kotha-shape) PGA: {np.median(np.log(df.loc[far,'PGA'].values/stage1.loc[far,'PGA'].values)):+.2f}, f=1: {np.median(np.log(df.loc[far,'f=1'].values/stage1.loc[far,'f=1'].values)):+.2f}, "
          f"f=10: {np.median(np.log(df.loc[far,'f=10'].values/stage1.loc[far,'f=10'].values)):+.2f}; median PSA(0.1 s)/PGA (selected rows) original -> new: "
          f"{np.median(orig.loc[sel,'f=10'].values/orig.loc[sel,'PGA'].values):.2f} -> {np.median(df.loc[sel,'f=10'].values/df.loc[sel,'PGA'].values):.2f}", flush=True)
