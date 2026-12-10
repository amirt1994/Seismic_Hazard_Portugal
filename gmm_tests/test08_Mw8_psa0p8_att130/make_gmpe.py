# -*- coding: utf-8 -*-
"""Builds 'Taherian 2025 modified' OpenQuake GSIMs: the repo's Taherian 2025 files (same structure, same Taherian 2024 variance terms, same
period grid) with the regression coefficients (MH/H0/H1, BETA_SA/PGA/PGV) replaced by the refit on the attenuation-modified data.
Usage: python make_gmpe.py [json] [suffix]   default: new_gmm_coeffs_test8.json  -> taherian_2025_modified_test8_{inland,offshore}.py
(with the Kotha-shape json and suffix 'selfcheck' it rebuilds the repo model and checks it reproduces it)."""
import os, re, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), 'oq_psha_models', 'repo_GMM-testing-Portugal', 'data', 'gmm_files')
js = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'new_gmm_coeffs_test8.json')
tag = sys.argv[2] if len(sys.argv) > 2 else 'modified'
C = json.load(open(js))
fmt = lambda a: np.array2string(np.asarray(a), separator=', ', precision=8, max_line_width=110, threshold=10 ** 9, floatmode='maxprec')
for key in ('inland', 'offshore'):
    d = C[key]; src = open(os.path.join(REPO, f'taherian_2025_{key}.py'), encoding='utf-8').read().replace('\r\n', '\n')
    per = np.array(d['periods']); beta = np.array(d['beta']); ims = d['ims']
    sa_per = np.array(eval(re.search(r'SA_PERIODS = (np\.array\(\[.*?\]\))', src, re.S).group(1), {'np': np}))
    cols = [int(np.argmin(np.abs(per - p))) for p in sa_per]
    assert all(abs(per[c] - p) / p < 1e-3 for c, p in zip(cols, sa_per)), 'period grid mismatch'
    th = d['theta']

    def sub(pat, new, flags=0):
        global src
        assert re.search(pat, src, flags), pat
        src = re.sub(pat, lambda m: new, src, count=1, flags=flags)
    sub(r'MH, H0, H1 = \([^)]*\)', f"MH, H0, H1 = ({th['Mh']:.8f}, {th['h0']:.8f}, {th['h1']:.8f})")
    sub(r'BETA_SA = np\.array\(.*?\]\]\)\s+# \(n_periods, 8\): c0\.\.c7', f"BETA_SA = np.array({fmt(beta[:, cols].T)})          # (n_periods, 8): c0..c7", re.S)
    sub(r'BETA_PGA = np\.array\(\[[^\]]*\]\)', f"BETA_PGA = np.array({fmt(beta[:, ims.index('PGA')])})")
    sub(r'BETA_PGV = np\.array\(\[[^\]]*\]\)', f"BETA_PGV = np.array({fmt(beta[:, ims.index('PGV')])})")
    if tag == 'modified':
        cls_old = f"Taherian2025{key.capitalize()}"; cls_new = f"Taherian2025ModifiedTest8{key.capitalize()}"
        src = src.replace(cls_old, cls_new)
        sub(r'"""\n', '"""\nTEST VERSION "Taherian 2025 modified test8": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.\n(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation\nrate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was changed as in test8_Mw8_psa0p8_att130/build_data.py (Kotha shape inland Mw>5 / offshore Mw>6, attenuation rate x0.6 and PSA/PGA x1.40 for Mw <= 7.5; Mw > 7.5: SA/PGA x0.80 and attenuation rate x1.30) (frequency-dependent: slope and\nQ term). See test8_Mw8_psa0p8_att130/build_data.py. Not for production.\n\n', 0)
        out = os.path.join(HERE, 'models_export', 'oq_gsim', f'taherian_2025_modified_test8_{key}.py')
    else:
        out = os.path.join(HERE, f'selfcheck_{key}.py')
    open(out, 'w', encoding='utf-8').write(src)
    print('wrote', out)
