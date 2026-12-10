# -*- coding: utf-8 -*-
"""TEST FIT 4 (attenuation rate -20 % beyond the last hinge and PSA/PGA +40 % for Mw > 6; see build_data.py).
Previous header: TEST FIT 2 (Kotha shape + attenuation rate beyond the last hinge halved for Mw > 6; see build_data_attenuation.py).
Previous header: TEST FIT on the Kotha-shape datasets (see build_data.py); otherwise identical to final_models_export/fitting/fit_new_gmm_rockavg_smooth.py.
Smooth-attenuation variant: same functional form as fit_new_gmm_rockavg.py
but WITHOUT the two piecewise geometric-spreading hinges (Rh1, Rh2) that
produced visible "tri-linear" kinks in log-log attenuation plots. Keeps:
  - bilinear magnitude term (Mh hinge)          -- controls magnitude scaling
  - magnitude-dependent near-source pseudo-depth h(M) = h0 + h1*max(M-5,0)
  - magnitude-dependent geometric-spreading slope (c3 + c4*(M-5))*lnR1
  - linear anelastic term c5*Rjb
  - mechanism c6*FM, depth c7*Z
i.e. a single continuous (smooth) log-distance term, same structure as
Kotha (2020)'s (c1+c2*(M-Mref))*lnR + c3*(R-Rref)/100 -- no hard hinges.
"""
import json, os, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(OUT, "data")      # TEST data: Kotha PSA/PGA shape for Mw > 6
CSV_IMS = ['f=0.25', 'f=0.32', 'f=0.5', 'f=0.67', 'f=0.8', 'f=1', 'f=1.3', 'f=1.6', 'f=2', 'f=2.5',
           'f=4', 'f=5', 'f=8', 'f=10', 'f=15', 'f=20', 'f=25', 'f=50', 'PGA', 'PGV']
G = 981.0
COEF = ['c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7']  # no Rh1/Rh2 hinge coefs


def period_of(c):
    return 0.01 if c == 'PGA' else (-1.0 if c == 'PGV' else 1.0 / float(c.split('=')[1]))


def load(fname):
    cols = ['Event_id', 'Mw', 'Focal Mech', 'Depth', 'Rjb'] + CSV_IMS
    df = pd.read_csv(os.path.join(DATA, fname), usecols=cols,
                     dtype={c: 'float32' for c in cols if c != 'Event_id'})
    Y = np.column_stack([np.log(df[c].values.astype(float)) if c == 'PGV'
                         else np.log(df[c].values.astype(float) / G) for c in CSV_IMS])
    return (df['Mw'].values.astype(float), df['Rjb'].values.astype(float),
            df['Depth'].values.astype(float), df['Focal Mech'].values.astype(float),
            df['Event_id'].values, Y)


def design(mw, rjb, dep, fm, th):
    Mh, h0, h1 = th
    h = h0 + h1 * np.clip(mw - 5.0, 0, None)
    lr = 0.5 * np.log(rjb ** 2 + h ** 2)
    return np.column_stack([np.ones_like(mw), mw, np.clip(mw - Mh, 0, None), lr, (mw - 5.0) * lr,
                            rjb, fm, dep])


def rss(th_free, mw, rjb, dep, fm, Y, mmax):
    Mh, h0, h1 = th_free
    if not (5.5 <= Mh <= mmax - 0.4 and 0.5 <= h0 <= 40 and 0 <= h1 <= 8):
        return 1e30
    X = design(mw, rjb, dep, fm, th_free)
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return float(((Y - X @ b) ** 2).sum())


def sigmas(res, ev):
    codes, inv = np.unique(ev, return_inverse=True)
    n_i = np.bincount(inv)
    tau = np.zeros(res.shape[1]); phi = np.zeros(res.shape[1])
    for k in range(res.shape[1]):
        m_i = np.bincount(inv, res[:, k]) / n_i
        within = res[:, k] - m_i[inv]
        ph2 = (within ** 2).sum() / (len(res) - len(codes))
        ta2 = max(m_i.var() - np.mean(ph2 / n_i), 0.0)
        tau[k], phi[k] = np.sqrt(ta2), np.sqrt(ph2)
    return tau, phi


def fit_region(key, fname, th0, mmax_hint):
    t0 = time.time()
    mw, rjb, dep, fm, ev, Y = load(fname)
    mmax = mw.max()
    uev = np.unique(ev)
    rng = np.random.default_rng(21)
    test_ev = set(rng.choice(uev, int(0.15 * len(uev)), replace=False).tolist())
    te = np.isin(ev, list(test_ev))
    tr = ~te
    sub = np.where(tr)[0]
    sub = rng.choice(sub, min(120000, len(sub)), replace=False)
    x0 = np.array(th0)
    r = minimize(rss, x0, args=(mw[sub], rjb[sub], dep[sub], fm[sub], Y[sub], mmax),
                 method='Nelder-Mead', options=dict(maxiter=300, xatol=1e-3, fatol=1e-3))
    th = tuple(r.x)
    print(f"[{key}] theta: Mh={th[0]:.2f} h0={th[1]:.2f} h1={th[2]:.2f} ({r.nit} it, {time.time()-t0:.0f}s)",
          flush=True)

    Xtr = design(mw[tr], rjb[tr], dep[tr], fm[tr], th)
    b_tr, *_ = np.linalg.lstsq(Xtr, Y[tr], rcond=None)
    Xte = design(mw[te], rjb[te], dep[te], fm[te], th)
    P_te = Xte @ b_tr
    res_te = P_te - Y[te]
    sd_y = Y[te].std(0)
    r2_te = 1 - (res_te ** 2).mean(0) / sd_y ** 2
    ip, i1 = CSV_IMS.index('PGA'), CSV_IMS.index('f=1')
    print(f"[{key}] held-out events: PGA rms={np.sqrt((res_te[:, ip]**2).mean()):.3f} R2={r2_te[ip]:.3f} | "
          f"SA1s rms={np.sqrt((res_te[:, i1]**2).mean()):.3f} R2={r2_te[i1]:.3f} | mean bias={res_te.mean():+.4f}",
          flush=True)
    np.savez(os.path.join(OUT, f"heldout_atten20_psa140_{key}.npz"), mw=mw[te], rjb=rjb[te], dep=dep[te],
             fm=fm[te], ev=ev[te], Y=Y[te], P=P_te)

    X = design(mw, rjb, dep, fm, th)
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ b
    tau, phi = sigmas(res, ev)
    r2 = 1 - (res ** 2).mean(0) / Y.std(0) ** 2
    out = dict(region=key, theta=dict(Mh=th[0], h0=th[1], h1=th[2]),
               coef_names=COEF, ims=CSV_IMS, periods=[period_of(c) for c in CSV_IMS],
               beta=b.tolist(), tau=tau.tolist(), phi=phi.tolist(),
               sigma=np.sqrt(tau ** 2 + phi ** 2).tolist(), r2_all=r2.tolist(), r2_heldout=r2_te.tolist(),
               mw_range=[float(mw.min()), float(mw.max())], rjb_range=[0.0, float(rjb.max())],
               depth_range=[float(dep.min()), float(dep.max())], n_rows=int(len(mw)), n_events=int(len(uev)))
    print(f"[{key}] release fit: n={len(mw):,} events={len(uev):,}  PGA: R2={r2[ip]:.3f} "
          f"tau={tau[ip]:.3f} phi={phi[ip]:.3f}  SA1s: tau={tau[i1]:.3f} phi={phi[i1]:.3f}", flush=True)
    print(f"[{key}] PGA coefs: " + ", ".join(f"{n}={v:+.4f}" for n, v in zip(COEF, b[:, ip])), flush=True)
    return out


if __name__ == '__main__':
    res = {
        'inland': fit_region('inland', 'inland_rock_avg_kothashape_atten20_psa140_Mw6.csv.gz', (7.0, 8.0, 1.0), 8.5),
        'offshore': fit_region('offshore', 'offshore_rock_avg_kothashape_atten20_psa140_Mw6.csv.gz', (7.0, 8.0, 1.0), 8.5),
    }
    json.dump(res, open(os.path.join(OUT, 'new_gmm_coeffs_atten20_psa140.json'), 'w'), indent=1)
    print("saved new_gmm_coeffs_atten20_psa140.json", flush=True)
