# -*- coding: utf-8 -*-
"""Test models (fitted on the Kotha-shape data) vs Taherian 2025 (installed in the OQ gsim folder) vs the Kotha model that supplied the shape.
Writes figures/*.png and shape_check.txt.  Run with the GEM conda python."""
import os, io, contextlib, importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.kotha_2020 import KothaEtAl2020ESHM20
from openquake.hazardlib.gsim.taherian_2026_inland import TaherianRegSmooth2026Inland
from openquake.hazardlib.gsim.taherian_2026_offshore import TaherianRegSmooth2026Offshore

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures'); os.makedirs(FIG, exist_ok=True)


def load(path, cls):
    sp = importlib.util.spec_from_file_location(cls, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, cls)()


T25 = {'inland': TaherianRegSmooth2026Inland(), 'offshore': TaherianRegSmooth2026Offshore()}
TST = {k: load(os.path.join(HERE, 'models_export', 'oq_gsim', f'taherian_kothashape_test_{k}.py'),
               f'TaherianKothaShapeTest2026{k.capitalize()}') for k in ('inland', 'offshore')}
KOT = KothaEtAl2020ESHM20(c3_epsilon=0.0)
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'),
               ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])
NAMES = ['Taherian 2025', 'Taherian test (Kotha shape, Mw > 6)', 'Kotha 2020 (ESHM20 region 5, c3_epsilon=0)']
COL = dict(zip(NAMES, ['#F08A4B', '#C0392B', '#8E44AD'])); LST = dict(zip(NAMES, ['--', '-', ':']))
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 13})


def ev(g, imt, mag, rjb, kreg):
    mag, rjb = np.broadcast_arrays(np.atleast_1d(np.asarray(mag, float)), np.atleast_1d(np.asarray(rjb, float)))
    c = np.recarray((mag.size,), dtype=DT); c.mag = mag.ravel(); c.rjb = rjb.ravel(); c.rrup = rjb.ravel(); c.hypo_depth = 10.0
    c.rake = -90.0; c.vs30 = 760.0; c.vs30measured = False; c.region = kreg; c.sids = np.arange(mag.size)
    m = np.zeros((1, mag.size)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()):
        g.compute(c, [imt], m, s, t, p)
    return np.exp(m[0])


PER = [0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
IMT = [(0.01, PGA())] + [(p, SA(p)) for p in PER]
MWS, DISTS = [6.5, 7.0, 7.5], [20, 50, 100]
lines = []
for region in ('inland', 'offshore'):
    mods = {NAMES[0]: T25[region], NAMES[1]: TST[region], NAMES[2]: KOT}
    kr = lambda n: 5
    # ---- response spectra (log-log), rows Mw, columns Rjb
    fig, axes = plt.subplots(len(MWS), len(DISTS), figsize=(14.5, 11.5), sharex=True)
    for i, M in enumerate(MWS):
        for j, R in enumerate(DISTS):
            ax = axes[i, j]
            for n, g in mods.items():
                ax.plot([p for p, _ in IMT], [ev(g, imt, M, R, 5)[0] for _, imt in IMT], LST[n], color=COL[n], lw=2.4)
            ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=0.3)
            ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(['PGA', '0.1', '1']); ax.minorticks_off()
            if i == 0: ax.set_title(f'Rjb = {R} km')
            if j == 0: ax.set_ylabel(f'Mw {M:g}\nSA (g)')
            if i == len(MWS) - 1: ax.set_xlabel('Period (s)')
    fig.legend(handles=[Line2D([0], [0], color=COL[n], lw=3, ls=LST[n], label=n) for n in NAMES], loc='lower center', ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=13)
    fig.suptitle(f'{region.capitalize()}: response spectra', fontsize=16, fontweight='bold'); fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(os.path.join(FIG, f'response_spectra_{region}.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

    # ---- magnitude scaling: PGA, SA(0.2), SA(1) at Rjb 20/50/100
    MAGS = np.arange(4.0, 8.501, 0.1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, R in zip(axes, DISTS):
        for n, g in mods.items():
            for imt, lw, al in ((SA(0.2), 2.8, 1.0), (SA(1.0), 1.8, 0.65)):
                ax.plot(MAGS, ev(g, imt, MAGS, R, 5), LST[n], color=COL[n], lw=lw, alpha=al)
        ax.axvline(6.0, color='0.6', lw=1, ls=':'); ax.set_yscale('log'); ax.grid(True, which='both', alpha=0.3)
        ax.set_title(f'Rjb = {R} km'); ax.set_xlabel('Mw'); ax.set_ylabel('Median (g)')
    fig.legend(handles=[Line2D([0], [0], color=COL[n], lw=3, ls=LST[n], label=n) for n in NAMES] +
               [Line2D([0], [0], color='0.2', lw=3, label='SA(0.2 s): thick'), Line2D([0], [0], color='0.2', lw=1.8, alpha=0.65, label='SA(1 s): thin')],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=12)
    fig.suptitle(f'{region.capitalize()}: magnitude scaling (grey dotted = Mw 6, above which the data shape was modified)', fontsize=15, fontweight='bold')
    fig.tight_layout(rect=[0, 0.16, 1, 0.95])
    fig.savefig(os.path.join(FIG, f'magnitude_scaling_{region}.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

    # ---- shape check: ln(SA/PGA) distance to Kotha, rms over periods 0.02-3 s, Mw 6.5-8, Rjb 10-200
    lines.append(f'[{region}] rms over T=0.02-3 s of ln[(SA/PGA)_model / (SA/PGA)_Kotha] (0 = identical shape), and mean ln(PGA_model/PGA_Taherian2025):')
    for M in (5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5):
        for R in (20, 50, 100):
            kp = ev(KOT, PGA(), M, R, 5)[0]; k = np.array([ev(KOT, SA(p), M, R, 5)[0] for p in PER]) / kp
            out = []
            for n in NAMES[:2]:
                g = mods[n]; pg = ev(g, PGA(), M, R, 5)[0]; sh = np.array([ev(g, SA(p), M, R, 5)[0] for p in PER]) / pg
                out.append(np.sqrt(np.mean(np.log(sh / k) ** 2)))
            lines.append(f'   Mw {M:3.1f} Rjb {R:3d}: Taherian 2025 {out[0]:.2f} | test {out[1]:.2f} | PGA test/2025 = {ev(mods[NAMES[1]], PGA(), M, R, 5)[0] / ev(mods[NAMES[0]], PGA(), M, R, 5)[0]:.2f}')
    print(f'[{region}] done', flush=True)
open(os.path.join(HERE, 'shape_check.txt'), 'w').write('\n'.join(lines))
print('\n'.join(lines))
