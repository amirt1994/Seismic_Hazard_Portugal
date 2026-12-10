# -*- coding: utf-8 -*-
"""Performance/shape plots of the test-5 Taherian model (Taherian2025ModifiedTest5*), inland and offshore, with the other GMMs for reference:
 (1) SA vs Rjb (PGA, SA 0.2 s, SA 1 s; Mw 5, 6, 7), (2) magnitude scaling (SA 0.2 s, SA 1 s; Rjb 10, 50, 100 km), (3) response spectra (Mw 5, 6, 7 x Rjb 10, 50, 100 km).
Settings as in make_all_models_comparison_plots.py: hypo depth 10 km, rake -90, Vs30 760 m/s (measured: inland True, offshore False); Kotha HighStress-Slow region 0 inland / 5 offshore,
Kotha default = ESHM20 region 5, c3_epsilon 0.  Run: D:/GEM_github/.conda/python.exe plot_performance.py"""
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
from openquake.hazardlib.gsim.taherian_2025_modified_test5_inland import Taherian2025ModifiedTest5Inland
from openquake.hazardlib.gsim.taherian_2025_modified_test5_offshore import Taherian2025ModifiedTest5Offshore
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); XV = os.path.join(ROOT, 'xana_validation')
OUT = os.path.join(HERE, 'figures_performance'); os.makedirs(OUT, exist_ok=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


XANA = {'inland': load('xi', os.path.join(XV, 'source', 'inland', 'xana_2025.py')).Morgadoetal2026_inland(),
        'offshore': load('xo', os.path.join(XV, 'source', 'offshore', 'xana_2025_offshore.py')).Morgadoetal2026_offshore()}
T5 = {'inland': Taherian2025ModifiedTest5Inland(), 'offshore': Taherian2025ModifiedTest5Offshore()}
T25 = {'inland': Taherian2025Inland(), 'offshore': Taherian2025Offshore()}
K_HS = KothaEtAl2020ESHM20(sigma_mu_epsilon=1.35563, c3_epsilon=1.732051); K_R5 = KothaEtAl2020ESHM20(c3_epsilon=0.0)
N5, N25 = 'Taherian 2025 (test 5 model)', 'Taherian 2025 before test changes'
NX, NH, NK = 'Xana et al. 2026', 'Kotha HighStress-Slow', 'Kotha default (region 5)'
COL = {N5: '#F08A4B', N25: '0.45', NX: '#2E7D32', NH: '#2F6DB5', NK: '#8E44AD'}
LS = {N5: '-', N25: '--', NX: '-', NH: '-.', NK: ':'}
LW = {N5: 3.2, N25: 2.0, NX: 2.2, NH: 2.2, NK: 2.4}
REG = {'inland': dict(kreg=0, kmeas=True), 'offshore': dict(kreg=5, kmeas=False)}
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'), ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 13, 'legend.fontsize': 12})


def models(r):
    k = REG[r]['kreg']
    return {NX: (XANA[r], k), N5: (T5[r], k), N25: (T25[r], k), NH: (K_HS, k), NK: (K_R5, 5)}


def ev(g, kreg, r, imt, mag, rjb):
    mag, rjb = np.broadcast_arrays(np.atleast_1d(np.asarray(mag, float)), np.atleast_1d(np.asarray(rjb, float)))
    c = np.recarray((mag.size,), dtype=DT); c.mag = mag.ravel(); c.rjb = rjb.ravel(); c.rrup = rjb.ravel(); c.hypo_depth = 10.0; c.rake = -90.0
    c.vs30 = 760.0; c.vs30measured = REG[r]['kmeas']; c.region = kreg; c.sids = np.arange(mag.size)
    m = np.zeros((1, mag.size)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()): g.compute(c, [imt], m, s, t, p)
    return np.exp(m[0])


RJB = np.logspace(0, np.log10(400), 80); MAGS = np.arange(4.0, 8.501, 0.05); MW_S = [5.0, 6.0, 7.0]; DISTS = [10, 50, 100]
IMS = [('PGA', PGA()), ('SA(0.2 s)', SA(0.2)), ('SA(1 s)', SA(1.0))]
SA_PER = sorted(p for p in (k.period for k in XANA['inland'].COEFFS.sa_coeffs) if 0.02 <= p <= 2.0)
IMT_SPEC = [(0.01, PGA())] + [(p, SA(p)) for p in SA_PER]
for r in ('inland', 'offshore'):
    mods = models(r); ttl = r.capitalize(); hl = [Line2D([0], [0], color=COL[n], lw=3, ls=LS[n], label=n) for n in mods]
    # ---- (1) SA vs Rjb: rows = IM, columns = Mw
    fig, axes = plt.subplots(3, 3, figsize=(15, 12.5), sharex=True)
    for i, (lab, imt) in enumerate(IMS):
        for j, M in enumerate(MW_S):
            ax = axes[i, j]
            for n, (g, k) in mods.items(): ax.plot(RJB, ev(g, k, r, imt, M, RJB), LS[n], color=COL[n], lw=LW[n])
            ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=0.3)
            if i == 0: ax.set_title(f'Mw {M:g}')
            if j == 0: ax.set_ylabel(f'{lab} (g)')
            if i == 2: ax.set_xlabel('Rjb (km)')
    fig.legend(handles=hl, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=12)
    fig.suptitle(f'{ttl}: spectral acceleration vs distance', fontsize=16, fontweight='bold'); fig.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig.savefig(os.path.join(OUT, f'psa_vs_rjb_{r}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)
    # ---- (2) magnitude scaling
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, R in zip(axes, DISTS):
        for n, (g, k) in mods.items():
            for imt, thick in ((SA(0.2), True), (SA(1.0), False)):
                ax.plot(MAGS, ev(g, k, r, imt, MAGS, R), LS[n], color=COL[n], lw=LW[n] if thick else 1.8, alpha=1.0 if thick else 0.65)
        ax.set_yscale('log'); ax.grid(True, which='both', alpha=0.3); ax.set_title(f'Rjb = {R} km'); ax.set_xlabel('Mw'); ax.set_ylabel('Median (g)')
    h2 = hl + [Line2D([0], [0], color='0.2', lw=3, label='SA(0.2 s): thick'), Line2D([0], [0], color='0.2', lw=1.8, alpha=0.65, label='SA(1 s): thin')]
    fig.legend(handles=h2, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=12)
    fig.suptitle(f'{ttl}: magnitude scaling', fontsize=15, fontweight='bold'); fig.tight_layout(rect=[0, 0.17, 1, 0.95])
    fig.savefig(os.path.join(OUT, f'magnitude_scaling_{r}.png'), dpi=190, bbox_inches='tight'); plt.close(fig)
    # ---- (3) response spectra
    pers = np.array([p for p, _ in IMT_SPEC]); fig, axes = plt.subplots(3, 3, figsize=(14.5, 11.5), sharex=True)
    for i, M in enumerate(MW_S):
        for j, R in enumerate(DISTS):
            ax = axes[i, j]
            for n, (g, k) in mods.items(): ax.plot(pers, [ev(g, k, r, imt, M, R)[0] for _, imt in IMT_SPEC], LS[n], color=COL[n], lw=LW[n])
            ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=0.3)
            ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(['PGA', '0.1', '1']); ax.minorticks_off()
            if i == 0: ax.set_title(f'Rjb = {R} km')
            if j == 0: ax.set_ylabel(f'Mw {M:g}\nSA (g)')
            if i == 2: ax.set_xlabel('Period (s)')
    fig.legend(handles=hl, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=12)
    fig.suptitle(f'{ttl}: response spectra', fontsize=16, fontweight='bold'); fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(os.path.join(OUT, f'response_spectra_{r}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)
    print(r, 'done', flush=True)
