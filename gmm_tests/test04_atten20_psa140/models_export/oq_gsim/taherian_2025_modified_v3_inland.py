# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified v3": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 20 % and the PSA/PGA ratios increased by 40 % (frequency-dependent: slope and
Q term). See test_atten20_psa140_Mw6/build_data.py. Not for production.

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

MH, H0, H1 = (5.69941461, 17.29901289, 0.00000230)
DEPTH_RANGE = (2.024, 29.729)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 2.39756993e+00, -1.94205183e-02, -8.74937498e-01, -1.60185093e+00,  3.57983473e-01, -4.83076881e-03,
  -4.88229072e-02, -2.49155402e-02],
 [ 2.79052469e+00, -2.24165909e-02, -8.35145853e-01, -1.60382788e+00,  3.41872831e-01, -5.44694052e-03,
  -4.67141839e-02, -2.40897236e-02],
 [ 2.89904066e+00, -3.77561494e-02, -8.54982856e-01, -1.58337251e+00,  3.48967838e-01, -5.66051057e-03,
  -4.50197700e-02, -2.38261926e-02],
 [ 2.75321237e+00, -1.44454708e-02, -8.48819748e-01, -1.55147357e+00,  3.54167559e-01, -5.88271868e-03,
  -4.29296780e-02, -2.34530796e-02],
 [ 2.15198870e+00,  8.19727800e-02, -8.20485193e-01, -1.51963153e+00,  3.58277898e-01, -5.82122084e-03,
  -4.14522446e-02, -2.29823355e-02],
 [ 9.09568407e-01,  2.95098589e-01, -8.36810686e-01, -1.48214360e+00,  3.20821572e-01, -6.10160479e-03,
  -4.05124432e-02, -2.26695093e-02],
 [-2.79460147e+00,  8.94756377e-01, -9.20269978e-01, -1.32941448e+00,  2.09100932e-01, -6.24763086e-03,
  -3.79173566e-02, -2.11352317e-02],
 [-4.62325684e+00,  1.18459892e+00, -9.72181903e-01, -1.26416954e+00,  1.58138656e-01, -5.94923461e-03,
  -3.67519114e-02, -2.02967554e-02],
 [-7.97159853e+00,  1.69739829e+00, -1.19444629e+00, -1.17750820e+00,  8.70510794e-02, -4.89342412e-03,
  -3.58232094e-02, -1.90740248e-02],
 [-9.48057181e+00,  1.93119177e+00, -1.29794952e+00, -1.16388269e+00,  5.73942257e-02, -4.45441242e-03,
  -3.52458848e-02, -1.87758908e-02],
 [-1.07232117e+01,  2.11122609e+00, -1.33144111e+00, -1.16294094e+00,  4.00124136e-02, -3.92274125e-03,
  -3.55792321e-02, -1.86271238e-02],
 [-1.17735522e+01,  2.25411067e+00, -1.39394704e+00, -1.16240666e+00,  2.89870750e-02, -3.57284958e-03,
  -3.61071845e-02, -1.85866892e-02],
 [-1.28491599e+01,  2.36816788e+00, -1.42380953e+00, -1.14510492e+00,  2.83767366e-02, -3.36159675e-03,
  -3.59872766e-02, -1.86996114e-02],
 [-1.32885221e+01,  2.37102222e+00, -1.40188220e+00, -1.14034529e+00,  4.84712888e-02, -3.09361416e-03,
  -3.60799194e-02, -1.88883131e-02],
 [-1.36373005e+01,  2.38251468e+00, -1.39069826e+00, -1.15339393e+00,  5.86708944e-02, -2.84562441e-03,
  -3.62340660e-02, -1.90632651e-02],
 [-1.37935655e+01,  2.32880324e+00, -1.34814808e+00, -1.19964251e+00,  8.95957113e-02, -2.19594829e-03,
  -3.69320726e-02, -1.93400929e-02],
 [-1.39921337e+01,  2.17868179e+00, -1.13511632e+00, -1.18440005e+00,  1.42034443e-01, -2.17278787e-03,
  -3.65969115e-02, -1.97521425e-02],
 [-1.38142341e+01,  2.04776565e+00, -1.00997078e+00, -1.19453489e+00,  1.79912041e-01, -1.98226480e-03,
  -3.65728667e-02, -1.99919308e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 2.15739127, -0.01391897, -0.89111338, -1.59098213,  0.37335376, -0.00448733, -0.04838584, -0.02513924])
BETA_PGV = np.array([ 0.27093212,  0.9685054 , -1.18073084, -1.43599576,  0.24489613, -0.00311317, -0.04392315, -0.01994824])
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


class Taherian2025ModifiedV3Inland(GMPE):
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
