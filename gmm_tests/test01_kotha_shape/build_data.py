# -*- coding: utf-8 -*-
"""TEST DATASET: revised EXSIM12 rock datasets (inland/offshore_rock_avg.csv.gz) with the spectral SHAPE of every Mw > 6 row replaced
by the Kotha et al. (2020) shape.

For each row with Mw > 6.0 (Mw 6.0 itself is NOT modified):
    PGA column            : unchanged (PGA = the 100 Hz value of the simulation)
    PGV column            : unchanged
    every f=... column    : PSA_f_new = PGA_row * [ SA_Kotha(T=1/f; Mw, Rjb) / PGA_Kotha(Mw, Rjb) ]
Kotha model = KothaEtAl2020ESHM20(c3_epsilon=0), ESHM20 region 5, Vs30 760 m/s, hypo_depth 10 km (the 'Depth' column of the revised files is
stale), i.e. the median; the ratio depends only on Mw and Rjb. Rows with Mw <= 6 are untouched.
Run with the GEM conda python:  D:/GEM_github/.conda/python.exe build_data.py"""
import os, io, contextlib
import numpy as np
import pandas as pd
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.kotha_2020 import KothaEtAl2020ESHM20

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r"D:\My projects\my thesis\PhD\Thesis\Chapter 1\ANN-Ground-Motion-Model-for-Western-Iberia-main\ANN"
OUT = os.path.join(HERE, 'data')
FREQ_COLS = ['f=0.25', 'f=0.32', 'f=0.5', 'f=0.67', 'f=0.8', 'f=1', 'f=1.3', 'f=1.6', 'f=2', 'f=2.5',
             'f=4', 'f=5', 'f=8', 'f=10', 'f=15', 'f=20', 'f=25', 'f=50']
MW_MIN = 6.0                                  # rows with Mw > MW_MIN are modified
G = KothaEtAl2020ESHM20(c3_epsilon=0.0)
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'),
               ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])


def kotha_ratios(mag, rjb):
    """SA(1/f)/PGA of the Kotha median at the given (Mw, Rjb) pairs -> (n, 18)"""
    n = len(mag)
    c = np.recarray((n,), dtype=DT)
    c.mag = mag; c.rjb = rjb; c.rrup = rjb; c.hypo_depth = 10.0; c.rake = -90.0
    c.vs30 = 760.0; c.vs30measured = False; c.region = 5; c.sids = np.arange(n)
    imts = [PGA()] + [SA(1.0 / float(f.split('=')[1])) for f in FREQ_COLS]
    m = np.zeros((len(imts), n)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()):
        G.compute(c, imts, m, s, t, p)
    return np.exp(m[1:] - m[0]).T


for key in ('inland', 'offshore'):
    df = pd.read_csv(os.path.join(SRC, f'{key}_rock_avg.csv.gz'))
    orig = df.copy()
    big = (df['Mw'] > MW_MIN + 1e-6).values
    pairs = df.loc[big, ['Mw', 'Rjb']].drop_duplicates().reset_index(drop=True)
    R = kotha_ratios(pairs['Mw'].values.astype(float), pairs['Rjb'].values.astype(float))
    rat = pd.DataFrame(R, columns=FREQ_COLS); rat.insert(0, 'Rjb', pairs['Rjb'].values); rat.insert(0, 'Mw', pairs['Mw'].values)
    rat.to_csv(os.path.join(OUT, f'kotha_psa_over_pga_ratios_{key}.csv'), index=False, float_format='%.6g')
    idx = df.loc[big, ['Mw', 'Rjb']].reset_index().merge(rat, on=['Mw', 'Rjb'], how='left').set_index('index')
    assert len(idx) == big.sum() and idx[FREQ_COLS].notna().all().all()
    pga = df.loc[big, 'PGA'].values.astype(float)
    for f in FREQ_COLS:
        df.loc[big, f] = (pga * idx[f].values).astype(df[f].dtype)

    # ---- checks
    assert (df.loc[~big].values == orig.loc[~big].values).all(), 'rows with Mw <= 6 changed'
    assert (df['PGA'] == orig['PGA']).all() and (df['PGV'] == orig['PGV']).all()
    chk = np.abs(np.log(df.loc[big, FREQ_COLS].values / df.loc[big, ['PGA']].values) - np.log(idx[FREQ_COLS].values)).max()
    df.to_csv(os.path.join(OUT, f'{key}_rock_avg_kothashape_Mw6.csv.gz'), index=False, compression='gzip')
    old_r = np.log(orig.loc[big, FREQ_COLS].values / orig.loc[big, ['PGA']].values)
    print(f"[{key}] rows {len(df):,}; modified {int(big.sum()):,} (Mw > {MW_MIN}: {sorted(df.loc[big, 'Mw'].unique())}); unique (Mw,Rjb) pairs {len(pairs)}\n"
          f"    max |ln(psa/pga) - ln(Kotha ratio)| after = {chk:.2e}; mean ln(new/old psa) over modified rows, by frequency:\n    " +
          ", ".join(f"{f}:{v:+.2f}" for f, v in zip(FREQ_COLS, (np.log(df.loc[big, FREQ_COLS].values / orig.loc[big, FREQ_COLS].values)).mean(0))), flush=True)
