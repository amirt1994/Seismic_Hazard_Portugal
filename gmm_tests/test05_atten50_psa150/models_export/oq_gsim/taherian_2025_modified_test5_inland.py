# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified test5": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was changed as in test5_atten50_psa150/build_data.py (Kotha shape inland Mw>5 / offshore Mw>6, attenuation rate x0.5 and PSA/PGA x1.50) (frequency-dependent: slope and
Q term). See test_test5_Mw6/build_data.py. Not for production.

Taherian et al. (2025) ground-motion model for inland SW Iberia (Portugal), rock sites
(reference Vs30 = 760 m/s, no site term). Developed from EXSIM stochastic simulations.

Inputs: mag, rjb (km), hypo_depth (km) and rake.
Intensity measures: PGA, PGV and SA (periods 0.02-4 s).
Range of application: Mw 3.0-8.5, Rjb 0-600 km.
Output: median (g for PGA and SA, cm/s for PGV) and standard deviations (total, inter-event, intra-event).
"""
import numpy as np

from openquake.hazardlib.gsim.base import GMPE
from openquake.hazardlib import const
from openquake.hazardlib.imt import PGA, PGV, SA

MH, H0, H1 = (5.77514151, 19.27169653, 0.00000007)
DEPTH_RANGE = (2.024, 29.729)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 5.51602292e+00, -4.08480924e-01, -9.18042311e-01, -1.95258678e+00,  4.68261616e-01, -5.92693144e-04,
  -5.01822960e-02, -2.49571387e-02],
 [ 5.90472700e+00, -3.95977294e-01, -8.68235504e-01, -1.97310512e+00,  4.49297637e-01, -1.17708201e-03,
  -4.76516470e-02, -2.41749968e-02],
 [ 5.93846512e+00, -3.92253429e-01, -9.25793489e-01, -1.95152514e+00,  4.56371283e-01, -1.38673082e-03,
  -4.62432157e-02, -2.39180604e-02],
 [ 5.57276676e+00, -3.20791848e-01, -1.01854626e+00, -1.90739594e+00,  4.61815453e-01, -1.64371206e-03,
  -4.48768078e-02, -2.35653658e-02],
 [ 4.49686885e+00, -1.23924808e-01, -1.19940667e+00, -1.84605272e+00,  4.66469515e-01, -1.62815287e-03,
  -4.47498891e-02, -2.31148068e-02],
 [ 3.07157026e+00,  1.22734510e-01, -1.27313718e+00, -1.79173594e+00,  4.27898300e-01, -2.09477106e-03,
  -4.43779902e-02, -2.28399642e-02],
 [-8.54652668e-01,  7.78654536e-01, -1.43560727e+00, -1.63938281e+00,  3.12422139e-01, -2.38917200e-03,
  -4.30542259e-02, -2.16506323e-02],
 [-2.83011957e+00,  1.09161965e+00, -1.47006543e+00, -1.56520392e+00,  2.52946678e-01, -2.35103275e-03,
  -4.22706631e-02, -2.10067523e-02],
 [-6.46121356e+00,  1.63039227e+00, -1.61397710e+00, -1.44175486e+00,  1.63498049e-01, -1.98307056e-03,
  -4.18424900e-02, -2.01328858e-02],
 [-8.02640915e+00,  1.86648545e+00, -1.67762756e+00, -1.41893517e+00,  1.27690299e-01, -1.81881131e-03,
  -4.14844533e-02, -1.99484215e-02],
 [-9.31798927e+00,  2.04901200e+00, -1.67933998e+00, -1.41046021e+00,  1.05382416e-01, -1.48323407e-03,
  -4.17086537e-02, -1.99077664e-02],
 [-1.03948781e+01,  2.18977282e+00, -1.71187796e+00, -1.40267027e+00,  9.07028438e-02, -1.29795596e-03,
  -4.20644809e-02, -1.99535395e-02],
 [-1.15217337e+01,  2.30063589e+00, -1.71208238e+00, -1.36834277e+00,  8.68173107e-02, -1.33993674e-03,
  -4.25779318e-02, -2.01831554e-02],
 [-1.19857466e+01,  2.29983989e+00, -1.67249110e+00, -1.35323898e+00,  1.05225905e-01, -1.18256424e-03,
  -4.28843381e-02, -2.04584937e-02],
 [-1.23252423e+01,  2.30729446e+00, -1.64629167e+00, -1.36473047e+00,  1.14330821e-01, -9.89570304e-04,
  -4.33393752e-02, -2.06984043e-02],
 [-1.24818280e+01,  2.25675080e+00, -1.60865615e+00, -1.41446365e+00,  1.44435280e-01, -2.95138039e-04,
  -4.42275327e-02, -2.10676757e-02],
 [-1.28426057e+01,  2.13104175e+00, -1.44947039e+00, -1.37534475e+00,  1.97320949e-01, -4.58616426e-04,
  -4.46512043e-02, -2.15415957e-02],
 [-1.27925323e+01,  2.02965855e+00, -1.39588127e+00, -1.37820564e+00,  2.36383571e-01, -2.65428288e-04,
  -4.49534066e-02, -2.17710612e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 5.12596083e+00, -3.71937277e-01, -1.01138647e+00, -1.93049442e+00,  4.84824957e-01, -2.52826664e-04,
 -5.03372127e-02, -2.51381880e-02])
BETA_PGV = np.array([ 2.01073311e+00,  7.58117431e-01, -1.24818556e+00, -1.62776257e+00,  3.06198502e-01, -9.32507651e-04,
 -4.50089799e-02, -1.99463043e-02])
TAU_SA = np.array([0.586797, 0.594194, 0.581547, 0.571526, 0.552996, 0.547286, 0.540025, 0.539698, 0.539749,
    0.536437, 0.5311, 0.532965, 0.530049, 0.532506, 0.529689, 0.529757, 0.52447, 0.519291])
PHI_SA = np.array([0.385028, 0.398904, 0.360417, 0.366348, 0.379416, 0.370299, 0.36004, 0.347921, 0.362387,
    0.358152, 0.350158, 0.364456, 0.361098, 0.351256, 0.371782, 0.364783, 0.401858, 0.395413])
TAU_PGA, PHI_PGA = 0.560535, 0.369216
TAU_PGV, PHI_PGV = 0.536437, 0.360848


def _design(mag, rjb, dep, fm):
    h = H0 + H1 * np.clip(mag - 5.0, 0, None)
    lr = 0.5 * np.log(rjb ** 2 + h ** 2)
    return np.column_stack([np.ones_like(mag), mag, np.clip(mag - MH, 0, None), lr,
                            (mag - 5.0) * lr, rjb, fm, dep])


def _interp(period, table):
    """table (n_periods,) or (n_periods, k), linear in log period."""
    if period < SA_PERIODS[0] - 1e-9 or period > SA_PERIODS[-1] + 1e-9:
        raise ValueError("SA(%s) outside the fitted period range %.3g-%.3g s"
                         % (period, SA_PERIODS[0], SA_PERIODS[-1]))
    lt = np.log(SA_PERIODS)
    x = np.log(period)
    if table.ndim == 1:
        return float(np.interp(x, lt, table))
    return np.array([np.interp(x, lt, table[:, j]) for j in range(table.shape[1])])


class Taherian2025ModifiedTest5Inland(GMPE):
    """inland regression GMM (see module docstring)."""
    DEFINED_FOR_TECTONIC_REGION_TYPE = const.TRT.STABLE_CONTINENTAL
    DEFINED_FOR_INTENSITY_MEASURE_TYPES = {PGA, PGV, SA}
    DEFINED_FOR_INTENSITY_MEASURE_COMPONENT = const.IMC.MEDIAN_HORIZONTAL
    DEFINED_FOR_STANDARD_DEVIATION_TYPES = {
        const.StdDev.TOTAL, const.StdDev.INTER_EVENT, const.StdDev.INTRA_EVENT}
    REQUIRES_SITES_PARAMETERS = set()
    DEFINED_FOR_REFERENCE_VELOCITY = 760.0
    REQUIRES_RUPTURE_PARAMETERS = {"mag", "hypo_depth", "rake"}
    REQUIRES_DISTANCES = {"rjb"}

    def compute(self, ctx: np.recarray, imts, mean, sig, tau, phi):
        mag = np.atleast_1d(ctx.mag).astype(float)
        rjb = np.maximum(np.atleast_1d(ctx.rjb).astype(float), 0.0)
        dep = np.clip(np.atleast_1d(ctx.hypo_depth).astype(float), *DEPTH_RANGE)
        r = ((np.atleast_1d(ctx.rake).astype(float) + 180.0) % 360.0) - 180.0
        fm = ((np.abs(r) <= 30.0) | (np.abs(r) >= 150.0)).astype(float)
        X = _design(mag, rjb, dep, fm)
        for m, imt in enumerate(imts):
            if imt.string == 'PGA':
                b, ta, ph = BETA_PGA, TAU_PGA, PHI_PGA
            elif imt.string == 'PGV':
                b, ta, ph = BETA_PGV, TAU_PGV, PHI_PGV
            else:
                b = _interp(imt.period, BETA_SA)
                ta = _interp(imt.period, TAU_SA)
                ph = _interp(imt.period, PHI_SA)
            mean[m] = X @ b
            tau[m] = ta
            phi[m] = ph
            sig[m] = np.sqrt(ta ** 2 + ph ** 2)
