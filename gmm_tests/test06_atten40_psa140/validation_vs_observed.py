# -*- coding: utf-8 -*-
"""TEST 6 model vs observed data (same procedure and figure style as the GitHub validation figures / validation - final - v2):
observed Portuguese PSA vs Xana et al. 2026, the TEST 6 Taherian model (Taherian2025ModifiedTest6*), Kotha 2020 HighStress-Slow and Kotha 2020 (ESHM20 region 5, c3_epsilon=0).
Run: D:/GEM_github/.conda/python.exe validation_vs_observed.py. Output: validation_vs_observed/{inland,offshore}/IM_vs_Rjb_Mw_*.png, Residual_histograms_*.png, validation_stats_test6.csv
(original docstring follows)


* Only records at stations with Vs30 > 500 m/s (vs30-stations.csv; stations without a Vs30 value are dropped).
* Rhyp -> Rjb with USGS ps2ff (Thompson & Worden 2017): Rhyp -> Repi with an assumed hypocentral depth of 10 km (the recordings
  have no focal depth), then Repi, Mw -> expected Rjb with the WC94 / all-mechanism / AR 1.7 / 0-20 km table. The shipped
  tables are epicentral-distance based, so there is no direct Rhyp table. Mean conversion only; ps2ff's extra variance is not propagated.
* Mw >= 4. Per-Mw-bin figures: 0.3-wide bins from Mw 4.0, bins with < 20 records merged into the lower neighbour.
* Residual = ln(observed) - ln(predicted); Z = residual / model total sigma (positive = model underpredicts)."""
import os, sys, io, contextlib, importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy import stats
from ps2ff.interpolate import PS2FF
from ps2ff.constants import DistType, MagScaling, Mechanism
from openquake.hazardlib.imt import PGA, SA
from openquake.hazardlib.gsim.kotha_2020 import KothaEtAl2020ESHM20

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
from openquake.hazardlib.gsim.taherian_2025_modified_test6_inland import Taherian2025ModifiedTest6Inland
from openquake.hazardlib.gsim.taherian_2025_modified_test6_offshore import Taherian2025ModifiedTest6Offshore
OBS = r"C:\Users\35191\Documents\ANN-Ground-Motion-Model-for-Western-Iberia\dual_events"
VS30 = pd.read_csv(os.path.join(OBS, 'vs30-stations.csv')).set_index('station')['vs30']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ Rhyp -> Rjb (ps2ff)
ASSUMED_DEPTH = 10.0
P2F = PS2FF.fromParams(DistType.Rjb, MagScaling.WC94, Mechanism.A, AR=1.7, min_seis_depth=0, max_seis_depth=20)


def rhyp_to_rjb(rhyp, mag, depth=ASSUMED_DEPTH):
    repi = np.sqrt(np.maximum(np.asarray(rhyp, float) ** 2 - depth ** 2, 0.1 ** 2))
    return P2F.r2r(repi, np.asarray(mag, float))


# ------------------------------------------------------------------ models and conventions
PERIODS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
COLS = ['PGA'] + [f'psa_{p:.2f}' for p in PERIODS[1:]]
IMTS = [PGA()] + [SA(p) for p in PERIODS[1:]]
PLOT_P = [0.01, 0.20, 0.60, 1.00]
HIST_P = [0.01, 0.20, 0.60, 1.00]
plab = lambda p: 'PGA' if p == 0.01 else f'SA({p:g} s)'
C_XANA, C_TAH, C_KOT, C_OBS = '#2E7D32', '#F08A4B', '#2F6DB5', '#4d4d4d'
H_XANA, H_TAH, H_KOT = '#4FAF6B', '#FF9966', '#4682B4'            # histogram bar colours (as in the reference figure)
DT = np.dtype([('mag', 'f8'), ('rjb', 'f8'), ('rrup', 'f8'), ('hypo_depth', 'f8'), ('rake', 'f8'), ('vs30', 'f8'),
               ('vs30measured', 'bool'), ('region', 'i4'), ('sids', 'i4')])


def kotha():
    return KothaEtAl2020ESHM20(sigma_mu_epsilon=1.35563, c3_epsilon=1.732051)


# extra model, only drawn in vs_observations_xlim_10-300km/with_Kotha_region5_c3eps0: Kotha et al. (2020) ESHM20, ESHM20 region 5
# (site parameter `region`), c3_epsilon = 0 (sigma_mu_epsilon left at its default 0)
EXTRA_NAME = 'Kotha 2020 (ESHM20 region 5, c3_epsilon=0)'
EXTRA = (KothaEtAl2020ESHM20(c3_epsilon=0.0), '#8E44AD', None, ':', 2.8)
V2 = True
ONLY_EXTRA = True
V2DIR = os.path.join(HERE, 'validation_vs_observed')
os.makedirs(V2DIR, exist_ok=True)
TAH_IN, TAH_OFF, TLAB = Taherian2025ModifiedTest6Inland(), Taherian2025ModifiedTest6Offshore(), 'Taherian test 6'
XANA_IN = load('xana_inland_mod', os.path.join(ROOT, 'xana_validation', 'source', 'inland', 'xana_2025.py')).Morgadoetal2026_inland()
XANA_OFF = load('xana_offshore_mod', os.path.join(ROOT, 'xana_validation', 'source', 'offshore', 'xana_2025_offshore.py')).Morgadoetal2026_offshore()
CONFIG = {
    'inland': dict(csv=OBS + r"\inland_data\psa_summary_hor.csv", title='Inland', kreg=0, kmeas=True,
                   models={'Xana et al. 2026 (inland)': (XANA_IN, C_XANA, H_XANA, '-', 3.2),
                           f'{TLAB} (inland)': (TAH_IN, C_TAH, H_TAH, '--', 2.8),
                           'Kotha 2020 HighStress-Slow': (kotha(), C_KOT, H_KOT, '-.', 2.4)}),
    'offshore': dict(csv=OBS + r"\Offshore_data\psa_summary_hor_off.csv", title='Offshore', kreg=5, kmeas=False,
                     models={'Xana et al. 2026 (offshore)': (XANA_OFF, C_XANA, H_XANA, '-', 3.2),
                             f'{TLAB} (offshore)': (TAH_OFF, C_TAH, H_TAH, '--', 2.8),
                             'Kotha 2020 HighStress-Slow': (kotha(), C_KOT, H_KOT, '-.', 2.4)}),
}


def run(g, cfg, mag, rjb, imts):
    mag, rjb = np.broadcast_arrays(np.atleast_1d(np.asarray(mag, float)), np.atleast_1d(np.asarray(rjb, float)))
    c = np.recarray((mag.size,), dtype=DT)
    c.mag = mag; c.rjb = rjb; c.rrup = rjb; c.hypo_depth = 10.0; c.rake = -90.0
    c.vs30 = 760.0; c.vs30measured = cfg['kmeas']; c.region = cfg['kreg']; c.sids = np.arange(mag.size)
    m = np.zeros((len(imts), mag.size)); s = np.zeros_like(m); t = np.zeros_like(m); p = np.zeros_like(m)
    with contextlib.redirect_stdout(io.StringIO()):
        g.compute(c, imts, m, s, t, p)
    return m, s


MMIN, WIDTH, MIN_REC = 4.0, 0.3, 20
blab = lambda lo, hi: f"{lo:.1f}-{hi:.1f}"


def make_bins(mag, mmin=MMIN, width=WIDTH, min_rec=MIN_REC):
    m = np.round(np.asarray(mag, float), 3)
    edges = np.round(np.arange(mmin, m.max() + width, width), 3)
    base = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if ((m >= lo) & (m < hi)).any()]
    cnt = lambda b: int(((m >= b[0]) & (m < b[1])).sum())
    out = []
    for b in base:
        if cnt(b) < min_rec and out and abs(out[-1][1] - b[0]) < 1e-9:
            out[-1] = (out[-1][0], b[1])
        else:
            out.append(b)
    i = 0
    while i < len(out) - 1:
        if cnt(out[i]) < min_rec and abs(out[i][1] - out[i + 1][0]) < 1e-9:
            out[i:i + 2] = [(out[i][0], out[i + 1][1])]
        else:
            i += 1
    return out


rows = []
for key, cfg in CONFIG.items():
    df = pd.read_csv(cfg['csv'])
    df = df[~df['channel'].astype(str).str.startswith('BH')]
    df = df[df.magnitude >= MMIN].copy()
    n0 = len(df)
    df['vs30'] = df.station.map(VS30)
    df = df[df.vs30 > 500].reset_index(drop=True)      # rock sites only; stations without a Vs30 value are dropped too
    print(f"[{key}] Vs30 > 500 m/s: kept {len(df)} of {n0} records", flush=True)
    df['Rjb'] = rhyp_to_rjb(df.Rhyp.values, df.magnitude.values)
    if not ONLY_EXTRA:
        df[['event_id', 'station', 'channel', 'magnitude', 'Rhyp', 'Rjb']].to_csv(
            os.path.join(OUT_VS, f'converted_distances_{key}.csv'), index=False, float_format='%.3f')
    print(f"[{key}] {len(df)} records, {df.event_id.nunique()} events; Rhyp {df.Rhyp.min():.0f}-{df.Rhyp.max():.0f} km -> "
          f"Rjb {df.Rjb.min():.0f}-{df.Rjb.max():.0f} km (mean Rjb/Rhyp {np.mean(df.Rjb / df.Rhyp):.3f})", flush=True)

    bins = make_bins(df.magnitude.values)
    mr = np.round(df.magnitude.values, 3)
    df['mbin'] = ''
    for lo, hi in bins:
        df.loc[(mr >= lo) & (mr < hi), 'mbin'] = blab(lo, hi)
    assert (df.mbin != '').all()
    names = list(cfg['models'])

    # ---- predictions at every record (own Mw, converted Rjb)
    LN, SG = {}, {}
    for nm, (g, *_r) in cfg['models'].items():
        m, s = run(g, cfg, df.magnitude.values, df.Rjb.values, IMTS)
        LN[nm] = np.log(df[COLS].values.astype(float).T) - m
        SG[nm] = s

    m, s_ = run(EXTRA[0], {**cfg, 'kreg': 5}, df.magnitude.values, df.Rjb.values, IMTS)
    LN[EXTRA_NAME] = np.log(df[COLS].values.astype(float).T) - m
    SG[EXTRA_NAME] = s_

    for nm in (names + [EXTRA_NAME] if V2 else names):
        for lab in [blab(*b) for b in bins] + ['all']:
            sel = np.ones(len(df), bool) if lab == 'all' else (df.mbin == lab).values
            evid = df.event_id.values[sel]
            for j, p in enumerate(PERIODS):
                r = LN[nm][j, sel]; evm = pd.Series(r).groupby(evid).mean(); z = r / SG[nm][j, sel]
                rows.append(dict(region=key, model=nm, mw_bin=lab, period_s=p, N_records=int(sel.sum()), N_events=len(evm),
                                 mean_Mw=df.magnitude.values[sel].mean(), mean_ln_resid=r.mean(),
                                 se_bias_by_event=(evm.std(ddof=1) / np.sqrt(len(evm))) if len(evm) >= 2 else np.nan,
                                 std_ln_resid=r.std(ddof=1), rms_ln=np.sqrt((r ** 2).mean()),
                                 mean_Z=z.mean(), std_Z=z.std(ddof=1), model_sigma=SG[nm][j, sel].mean()))

    # ============ per-Mw-bin figures: IM vs Rjb
    VARIANTS = [('vs_observations', None, False), ('vs_observations_xlim_10-300km', (10.0, 300.0), False),
                (os.path.join('vs_observations_xlim_10-300km', 'with_Kotha_region5_c3eps0'), (10.0, 300.0), True)]
    for folder, fixed, extra in ([(V2DIR, (10.0, 300.0), True)] if V2 else (VARIANTS[2:] if ONLY_EXTRA else VARIANTS)):
        mods = {**cfg['models'], **({EXTRA_NAME: EXTRA} if extra else {})}
        for lo, hi in bins:
            lab = blab(lo, hi); b = df[df.mbin == lab]; mc = b.magnitude.mean()
            xlo, xhi = fixed if fixed else (0.8 * b.Rjb.min(), 1.25 * b.Rjb.max())
            xticks = [t for t in (10, 20, 30, 50, 70, 100, 150, 200, 300, 400, 600) if xlo <= t <= xhi]
            dgrid = np.logspace(np.log10(xlo), np.log10(xhi), 100)
            curves = {nm: np.exp(run(g, {**cfg, 'kreg': 5} if nm == EXTRA_NAME else cfg, np.full_like(dgrid, mc), dgrid, IMTS)[0])
                      for nm, (g, *_r) in mods.items()}
            fig, axes = plt.subplots(2, 2, figsize=(12.5, 10)); axes = axes.ravel()
            for ax, p in zip(axes, PLOT_P):
                k = PERIODS.index(p)
                ax.scatter(b.Rjb, b[COLS[k]], c=C_OBS, s=62, alpha=0.65, edgecolors='black', linewidths=0.9, label='Observed', zorder=5)
                vals = [b[COLS[k]].values[(b.Rjb.values >= xlo) & (b.Rjb.values <= xhi)]]
                inr = np.ones_like(dgrid, bool) if fixed else (dgrid >= 0.9 * b.Rjb.min()) & (dgrid <= 1.1 * b.Rjb.max())
                for nm, (g, col, hcol, ls, lw) in mods.items():
                    ax.plot(dgrid, curves[nm][k], ls, c=col, lw=lw, label=nm, zorder=4)
                    vals.append(curves[nm][k][inr])
                v = np.concatenate(vals)
                ax.set_ylim(v.min() / 2.0, v.max() * 2.0)
                ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(xlo, xhi); ax.set_xticks(xticks)
                ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
                ax.grid(True, which='both', alpha=0.3, ls='--')
                ax.set_xlabel('Rjb (km)', fontsize=12, fontweight='bold'); ax.set_ylabel('Acceleration (g)', fontsize=12, fontweight='bold')
                ax.set_title(plab(p), fontsize=13, fontweight='bold')
            axes[0].legend(fontsize=9, loc='lower left')
            fig.suptitle(f"{cfg['title']}: ground motion vs distance, Mw bin [{lo:.1f}, {hi:.1f}) - models at mean Mw {mc:.2f}, N = {len(b)} records\n"
                         f"Rock sites", fontsize=13.5, fontweight='bold')
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            od = os.path.join(HERE, folder, key); os.makedirs(od, exist_ok=True)
            fig.savefig(os.path.join(od, f"IM_vs_Rjb_Mw_{lab}.png"), dpi=150, bbox_inches='tight'); plt.close(fig)

    # ============ residual histograms (all Mw >= 4): models x periods
    HCOL = {**{nm: v[2] for nm, v in cfg['models'].items()}, EXTRA_NAME: '#B07CC6'}
    for hdir, hextra in (((V2DIR, True),) if V2 else
                         ((OUT_HIST, False), (os.path.join(OUT_HIST, 'with_Kotha_region5_c3eps0'), True))):
        if ONLY_EXTRA and not hextra:
            continue
        os.makedirs(hdir, exist_ok=True)
        hnames = names + ([EXTRA_NAME] if hextra else [])
        with plt.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'axes.linewidth': 1.3,
                             'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                             'xtick.major.size': 5, 'ytick.major.size': 5}):
            figh = 3.7 * len(hnames) + 1.5                 # panels slightly wider than tall; fixed top margin (inches) for the titles
            fig, axes = plt.subplots(len(hnames), len(HIST_P), figsize=(16, figh),
                                     gridspec_kw={'hspace': 0.45, 'wspace': 0.27, 'top': 1 - 1.25 / figh, 'bottom': 0.75 / figh,
                                                  'left': 0.2, 'right': 0.985})
            for i, nm in enumerate(hnames):
                hcol = HCOL[nm]
                ytop = 0.6
                for p_ in HIST_P:
                    z_ = LN[nm][PERIODS.index(p_)] / SG[nm][PERIODS.index(p_)]
                    ytop = max(ytop, 1.25 * max(np.histogram(z_, bins=np.linspace(-6, 6, 25), density=True)[0].max(),
                                                stats.norm.pdf(0, 0, z_.std(ddof=1))))
                ytop = np.ceil(ytop * 10) / 10
                for j, p in enumerate(HIST_P):
                    ax = axes[i, j]; k = PERIODS.index(p)
                    z = LN[nm][k] / SG[nm][k]
                    cnt, ed = np.histogram(z, bins=np.linspace(-6, 6, 25), density=True)
                    ax.bar((ed[:-1] + ed[1:]) / 2, cnt, width=np.diff(ed)[0], color=hcol, alpha=0.95, edgecolor='black', linewidth=0.8)
                    xf = np.linspace(-6, 6, 300)
                    ax.plot(xf, stats.norm.pdf(xf, z.mean(), z.std(ddof=1)), 'k-', lw=2.8, zorder=10)
                    ax.plot(xf, stats.norm.pdf(xf, 0, 1), '--', color='0.3', lw=2.2, zorder=9)
                    ax.text(0.05, 0.95, f"N={len(z)}\nMean(Z)={z.mean():.1f}".replace("-0.0", "0.0"), transform=ax.transAxes, fontsize=12, va='top',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
                    ax.set_xlim(-6, 6); ax.set_ylim(0, ytop); ax.set_xticks([-6, -3, 0, 3, 6])
                    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.7); ax.tick_params(labelsize=13)
                    if i == len(hnames) - 1: ax.set_xlabel('Normalized Residual (Z)', fontsize=13, fontweight='bold')
                    if j == 0: ax.set_ylabel(nm.replace(' (', '\n('), fontsize=12, fontweight='bold', rotation=0, ha='right', va='center', labelpad=20)
                    if i == 0: ax.set_title('P=0.01s\n(PGA)' if p == 0.01 else f'P={p:g}s', fontsize=13, fontweight='bold', pad=10)
                    if i == 0 and j == 0:
                        ax.legend(handles=[Line2D([0], [0], color='k', lw=2.8, label='Fitted Normal'),
                                           Line2D([0], [0], color='0.3', lw=2.2, ls='--', label='Standard Normal'),
                                           Patch(facecolor='0.75', edgecolor='black', label='Data')],
                                  loc='upper right', fontsize=8, framealpha=0.95, borderpad=0.4, labelspacing=0.3, edgecolor='black')
            fig.suptitle(f"Normalized Residual Distributions for Ground Motion Models\nPortuguese {cfg['title']} Ground Motion Database (M \u2265 4, Rock sites)",
                         fontsize=16, fontweight='bold', y=1 - 0.1 / figh, va='top')
            fig.savefig(os.path.join(hdir, f"Residual_histograms_{key}.png"), dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"[{key}] bins: " + ", ".join(f"{blab(*b)}: {(df.mbin == blab(*b)).sum()} rec" for b in bins), flush=True)

if ONLY_EXTRA and not V2:
    sys.exit(0)
st = pd.DataFrame(rows)
st.to_csv(os.path.join(V2DIR, 'validation_stats_test6.csv') if V2 else os.path.join(OUT_VS, 'vs_observations_stats_all_models.csv'),
          index=False, float_format='%.5g')
for key in CONFIG:
    s = st[st.region == key]
    print(f"\n{key}: mean ln(obs/pred) at PGA | 0.2 s | 0.6 s | 1.0 s ; mean|bias|, rms over 12 periods ; (Z mean/std at PGA)")
    for lab in list(dict.fromkeys(s.mw_bin)):
        for nm in dict.fromkeys(s.model):
            r = s[(s.mw_bin == lab) & (s.model == nm)]
            cells = [f"{r[np.isclose(r.period_s, p)].iloc[0].mean_ln_resid:+.2f}" for p in (0.01, 0.2, 0.6, 1.0)]
            q = r[np.isclose(r.period_s, 0.01)].iloc[0]
            print(f"  Mw {lab:8s} {nm[:22]:22s}: " + " | ".join(f"{c:>6s}" for c in cells) +
                  f"   mean|bias|={r.mean_ln_resid.abs().mean():.2f} rms={np.sqrt((r.rms_ln ** 2).mean()):.2f}   Z(PGA)={q.mean_Z:+.2f}/{q.std_Z:.2f}")
