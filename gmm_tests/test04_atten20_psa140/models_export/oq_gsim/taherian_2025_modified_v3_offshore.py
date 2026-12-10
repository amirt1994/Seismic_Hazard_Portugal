# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified v3": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 20 % and the PSA/PGA ratios increased by 40 % (frequency-dependent: slope and
Q term). See test_atten20_psa140_Mw6/build_data.py. Not for production.

Taherian et al. (2025) ground-motion model for offshore SW Iberia (Portugal), rock sites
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

MH, H0, H1 = (6.39660961, 19.98058595, 6.72371891)
DEPTH_RANGE = (2.051, 29.951)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 1.52115020e+00,  5.13894222e-01, -8.92233392e-01, -1.78324982e+00,  2.01938989e-01, -2.73450324e-03,
  -4.39206012e-02, -4.72751293e-02],
 [ 1.55955750e+00,  5.77002824e-01, -8.31708179e-01, -1.77372496e+00,  1.66995672e-01, -3.03971953e-03,
  -4.13211053e-02, -4.56726937e-02],
 [ 1.62541953e+00,  5.62113537e-01, -8.84876908e-01, -1.74739083e+00,  1.74905252e-01, -3.17886715e-03,
  -3.98245816e-02, -4.46504160e-02],
 [ 1.40894013e+00,  5.86629039e-01, -9.42708519e-01, -1.70359260e+00,  1.85507468e-01, -3.40544760e-03,
  -3.81825411e-02, -4.33854389e-02],
 [ 7.29476703e-01,  6.79800668e-01, -1.03120055e+00, -1.65372834e+00,  2.04241972e-01, -3.50122916e-03,
  -3.72915096e-02, -4.19171774e-02],
 [-6.12160706e-01,  9.14594654e-01, -1.06918693e+00, -1.62758894e+00,  1.68608084e-01, -3.81264857e-03,
  -3.69057352e-02, -4.12366958e-02],
 [-4.18529099e+00,  1.54304963e+00, -1.17077158e+00, -1.58778471e+00,  6.69674196e-02, -3.50770129e-03,
  -3.71457198e-02, -3.97007871e-02],
 [-5.79164561e+00,  1.81783945e+00, -1.20769418e+00, -1.58257417e+00,  2.61922520e-02, -3.00784518e-03,
  -3.74535848e-02, -3.90140070e-02],
 [-8.52403861e+00,  2.23477633e+00, -1.38283452e+00, -1.57242024e+00, -1.85560327e-02, -2.01693275e-03,
  -3.83622849e-02, -3.81659671e-02],
 [-9.80216370e+00,  2.42503523e+00, -1.44981661e+00, -1.57640085e+00, -3.87071992e-02, -1.73561688e-03,
  -3.84277045e-02, -3.80751886e-02],
 [-1.08489283e+01,  2.56598217e+00, -1.44780979e+00, -1.58413173e+00, -4.62741317e-02, -1.39454462e-03,
  -3.93472764e-02, -3.81489536e-02],
 [-1.17042761e+01,  2.66420113e+00, -1.48062567e+00, -1.58428844e+00, -4.85391796e-02, -1.23454131e-03,
  -3.96893105e-02, -3.82720612e-02],
 [-1.25482192e+01,  2.72190545e+00, -1.48244797e+00, -1.56122142e+00, -3.76577623e-02, -1.24315655e-03,
  -3.97282376e-02, -3.85641645e-02],
 [-1.27935708e+01,  2.67217336e+00, -1.44929830e+00, -1.54101449e+00, -5.84921556e-03, -1.18154784e-03,
  -3.95073109e-02, -3.88596420e-02],
 [-1.30392688e+01,  2.65331812e+00, -1.42384782e+00, -1.54209212e+00,  1.07156327e-02, -1.09883903e-03,
  -3.96961643e-02, -3.91053744e-02],
 [-1.30522833e+01,  2.55139643e+00, -1.37654042e+00, -1.56018672e+00,  5.30585454e-02, -7.49658557e-04,
  -4.01564765e-02, -3.94500931e-02],
 [-1.31651533e+01,  2.36175912e+00, -1.18109654e+00, -1.50779502e+00,  1.19994870e-01, -9.81214612e-04,
  -3.91537218e-02, -3.99306356e-02],
 [-1.29620442e+01,  2.21341062e+00, -1.08813224e+00, -1.49450797e+00,  1.66481120e-01, -9.32309370e-04,
  -3.90666331e-02, -4.01721233e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 1.4432579 ,  0.47556219, -0.96542841, -1.77020868,  0.23372004, -0.00258935, -0.04370376, -0.04562956])
BETA_PGV = np.array([ 4.39437130e-01,  1.33992653e+00, -1.25703523e+00, -1.77782087e+00,  1.35286830e-01, -1.45623163e-03,
 -4.53376319e-02, -3.95994356e-02])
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


class Taherian2025ModifiedV3Offshore(GMPE):
    """offshore regression GMM (see module docstring)."""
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
