# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified test5": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was changed as in test5_atten50_psa150/build_data.py (Kotha shape inland Mw>5 / offshore Mw>6, attenuation rate x0.5 and PSA/PGA x1.50) (frequency-dependent: slope and
Q term). See test_test5_Mw6/build_data.py. Not for production.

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

MH, H0, H1 = (6.59238905, 21.84876764, 5.73899756)
DEPTH_RANGE = (2.051, 29.951)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 3.98220352e+00,  1.49138541e-01, -9.49979130e-01, -1.96474933e+00,  2.89357889e-01, -1.09716958e-03,
  -4.43860775e-02, -4.72743687e-02],
 [ 3.99616257e+00,  2.19221952e-01, -8.83272556e-01, -1.95595602e+00,  2.55387898e-01, -1.38135836e-03,
  -4.17856417e-02, -4.56722196e-02],
 [ 4.06722672e+00,  2.02732910e-01, -9.37959019e-01, -1.92894911e+00,  2.63853675e-01, -1.51970020e-03,
  -4.03068271e-02, -4.46499357e-02],
 [ 3.85118646e+00,  2.26031703e-01, -1.00251317e+00, -1.88355872e+00,  2.75333791e-01, -1.74839218e-03,
  -3.86935058e-02, -4.33848887e-02],
 [ 3.17918991e+00,  3.16860490e-01, -1.10809853e+00, -1.83228430e+00,  2.95723598e-01, -1.84225161e-03,
  -3.78481743e-02, -4.19164098e-02],
 [ 1.82809306e+00,  5.51905200e-01, -1.15360260e+00, -1.80457656e+00,  2.60237838e-01, -2.15015928e-03,
  -3.74488602e-02, -4.12358588e-02],
 [-1.76556902e+00,  1.18093690e+00, -1.27150645e+00, -1.76171662e+00,  1.58683992e-01, -1.83330813e-03,
  -3.76369598e-02, -3.96998102e-02],
 [-3.44129593e+00,  1.46544208e+00, -1.31067414e+00, -1.75095021e+00,  1.15003714e-01, -1.38717661e-03,
  -3.78928641e-02, -3.90129858e-02],
 [-6.42180550e+00,  1.91732361e+00, -1.48645791e+00, -1.72057934e+00,  5.84621701e-02, -6.30235889e-04,
  -3.86595863e-02, -3.81647319e-02],
 [-7.78055026e+00,  2.11956059e+00, -1.55503190e+00, -1.71893210e+00,  3.42944206e-02, -4.18915742e-04,
  -3.86718776e-02, -3.80738633e-02],
 [-8.89695645e+00,  2.27191329e+00, -1.55410771e+00, -1.72255778e+00,  2.36576403e-02, -1.32989371e-04,
  -3.95564987e-02, -3.81475729e-02],
 [-9.80007210e+00,  2.37790968e+00, -1.58904428e+00, -1.72016536e+00,  1.90022369e-02, -1.00402230e-05,
  -3.98738475e-02, -3.82706044e-02],
 [-1.07037482e+01,  2.44469241e+00, -1.59352651e+00, -1.69268507e+00,  2.75785738e-02, -6.75189302e-05,
  -3.99034526e-02, -3.85626283e-02],
 [-1.09870045e+01,  2.40113498e+00, -1.56156951e+00, -1.66969730e+00,  5.81504829e-02, -4.08820346e-05,
  -3.96969035e-02, -3.88580529e-02],
 [-1.12531357e+01,  2.38637720e+00, -1.53797611e+00, -1.67012326e+00,  7.39849381e-02,  2.59342704e-05,
  -3.98907248e-02, -3.91037397e-02],
 [-1.12792607e+01,  2.28870366e+00, -1.49561365e+00, -1.68906339e+00,  1.15910296e-01,  3.60465939e-04,
  -4.03737529e-02, -3.94483489e-02],
 [-1.14587036e+01,  2.10920476e+00, -1.30741607e+00, -1.62919574e+00,  1.82829668e-01,  6.09925852e-05,
  -3.94350468e-02, -3.99288002e-02],
 [-1.12731304e+01,  1.96363389e+00, -1.22067859e+00, -1.61311742e+00,  2.29954295e-01,  7.98007963e-05,
  -3.93926815e-02, -4.01701935e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 3.92188108e+00,  1.06962389e-01, -1.03033965e+00, -1.95157330e+00,  3.21715717e-01, -9.55586325e-04,
 -4.41971990e-02, -4.56286388e-02])
BETA_PGV = np.array([ 2.47255578e+00,  1.04022248e+00, -1.34075405e+00, -1.93079278e+00,  2.02070377e-01, -1.85126992e-04,
 -4.55667232e-02, -3.95979248e-02])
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


class Taherian2025ModifiedTest5Offshore(GMPE):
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
