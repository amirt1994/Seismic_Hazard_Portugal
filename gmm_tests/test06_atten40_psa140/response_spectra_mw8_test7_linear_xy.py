# -*- coding: utf-8 -*-
"""Figures 1 and 3 with Mw 8 added. Taherian 2025 curve: Mw 5, 6, 7 = Taherian 2025 model of the note (repo taherian_2025_*.py); Mw 8 row = test-7 model (test7_atten40_psa140_nolift_Mw75). Other models as in the note."""
import os, io, contextlib, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.kotha_2020 import KothaEtAl2020ESHM20
from openquake.hazardlib.gsim.taherian_2025_inland import Taherian2025Inland
from openquake.hazardlib.gsim.taherian_2025_offshore import Taherian2025Offshore
from openquake.hazardlib.gsim.taherian_2025_modified_test7_inland import Taherian2025ModifiedTest7Inland
from openquake.hazardlib.gsim.taherian_2025_modified_test7_offshore import Taherian2025ModifiedTest7Offshore

HERE = os.path.dirname(os.path.abspath(__file__)); XV = os.path.join(os.path.dirname(HERE), 'xana_validation')
OUT = os.path.join(os.path.dirname(HERE), 'figures_note_mw8_test7_linear_xy'); os.makedirs(OUT, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


XANA = {'inland': load('xi', os.path.join(XV, 'source', 'inland', 'xana_2025.py')).Morgadoetal2026_inland(),
        'offshore': load('xo', os.path.join(XV, 'source', 'offshore', 'xana_2025_offshore.py')).Morgadoetal2026_offshore()}
TAH = {'inland': Taherian2025Inland(), 'offshore': Taherian2025Offshore()}
TAH8 = {'inland': Taherian2025ModifiedTest7Inland(), 'offshore': Taherian2025ModifiedTest7Offshore()}   # Mw 8 row only (test 7)
K_HS = KothaEtAl2020ESHM20(sigma_mu_epsilon=1.35563, c3_epsilon=1.732051); K_R5 = KothaEtAl2020ESHM20(c3_epsilon=0.0)
NX, NT, NH, NK = 'Xana et al. 2026', 'Taherian 2025', 'Kotha 2020 HighStress-Slow', 'Kotha 2020 (ESHM20 region 5, c3_epsilon=0)'
COL = {NX: '#2E7D32', NT: '#F08A4B', NH: '#2F6DB5', NK: '#8E44AD'}
LS = {NX: '-', NT: '--', NH: '-.', NK: ':'}
REG = {'inland': dict(kreg=0, kmeas=True), 'offshore': dict(kreg=5, kmeas=False)}
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'), ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 13, 'legend.fontsize': 12})


def ev(g, kreg, r, imt, mag, rjb):
    c = np.recarray((1,), dtype=DT); c.mag = mag; c.rjb = rjb; c.rrup = rjb; c.hypo_depth = 10.0; c.rake = -90.0
    c.vs30 = 760.0; c.vs30measured = REG[r]['kmeas']; c.region = kreg; c.sids = 0
    m = np.zeros((1, 1)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()): g.compute(c, [imt], m, s, t, p)
    return float(np.exp(m[0, 0]))


MW_S = [5.0, 6.0, 7.0, 8.0]; DISTS = [10, 50, 100]
SA_PER = sorted(p for p in (k.period for k in XANA['inland'].COEFFS.sa_coeffs) if 0.02 <= p <= 2.0)
IMT_SPEC = [(0.01, PGA())] + [(p, SA(p)) for p in SA_PER]
pers = np.array([p for p, _ in IMT_SPEC])
for r in ('inland', 'offshore'):
    k = REG[r]['kreg']; mods = {NX: (XANA[r], k), NT: (TAH[r], k), NH: (K_HS, k), NK: (K_R5, 5)}
    fig, axes = plt.subplots(len(MW_S), len(DISTS), figsize=(14.5, 15.2), sharex=True)
    for i, M in enumerate(MW_S):
        for j, R in enumerate(DISTS):
            ax = axes[i, j]
            for n, (g, kk) in mods.items():
                if n == NT and M == 8.0: g = TAH8[r]
                ax.plot(pers, [ev(g, kk, r, imt, M, R) for _, imt in IMT_SPEC], LS[n], color=COL[n], lw=2.4)
            ax.set_xlim(-0.04, 2.04); ax.set_ylim(bottom=0); ax.grid(True, which='both', alpha=0.3)
            ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0]); ax.set_xticklabels(['PGA', '0.5', '1', '1.5', '2']); ax.minorticks_off()
            if i == 0: ax.set_title(f'Rjb = {R} km')
            if j == 0: ax.set_ylabel(f'Mw {M:g}\nSA (g)')
            if i == len(MW_S) - 1: ax.set_xlabel('Period (s)')
    fig.legend(handles=[Line2D([0], [0], color=COL[n], lw=3, ls=LS[n], label=n) for n in mods], loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=13)
    fig.suptitle(f'{r.capitalize()}: response spectra', fontsize=16, fontweight='bold'); fig.tight_layout(rect=[0, 0.035, 1, 0.975])
    fig.savefig(os.path.join(OUT, f'response_spectra_{r}_Mw5to8.png'), dpi=170, bbox_inches='tight'); plt.close(fig)
    print(r, 'done', flush=True)
