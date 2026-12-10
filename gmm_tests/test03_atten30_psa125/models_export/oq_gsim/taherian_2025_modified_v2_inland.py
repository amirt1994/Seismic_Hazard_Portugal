# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified v2": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6 only, (1) the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 30 % (frequency-dependent: slope and
Q term) and (2) the PSA/PGA ratios were increased by 25 % (tapering to 0 between 10 and 50 Hz). See test_atten30_psa125_Mw6/build_data.py.
Not for production.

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

MH, H0, H1 = (5.68279641, 18.10731432, 0.00000027)
DEPTH_RANGE = (2.024, 29.729)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 3.47868302e+00, -1.60537429e-01, -8.53914028e-01, -1.70895428e+00,  3.96085753e-01, -3.82697496e-03,
  -4.91966750e-02, -2.49154241e-02],
 [ 3.87635599e+00, -1.67173469e-01, -8.33736521e-01, -1.70850089e+00,  3.79706002e-01, -4.47006786e-03,
  -4.71094072e-02, -2.40888711e-02],
 [ 3.98690385e+00, -1.84139308e-01, -8.58897778e-01, -1.68675586e+00,  3.86855450e-01, -4.69432865e-03,
  -4.54162059e-02, -2.38251684e-02],
 [ 3.84152181e+00, -1.62562053e-01, -8.58987240e-01, -1.65313400e+00,  3.92042950e-01, -4.93011242e-03,
  -4.33276351e-02, -2.34518413e-02],
 [ 3.24071155e+00, -6.81600948e-02, -8.38473079e-01, -1.61930273e+00,  3.96071181e-01, -4.88560756e-03,
  -4.18527056e-02, -2.29808133e-02],
 [ 1.97327224e+00,  1.48980036e-01, -8.54771669e-01, -1.58053050e+00,  3.57741137e-01, -5.17428483e-03,
  -4.09172597e-02, -2.26679648e-02],
 [-1.80867769e+00,  7.59751849e-01, -9.38264979e-01, -1.42194071e+00,  2.43720888e-01, -5.35409605e-03,
  -3.83415291e-02, -2.11336302e-02],
 [-3.72362428e+00,  1.06224724e+00, -9.91647421e-01, -1.34960774e+00,  1.89661379e-01, -5.12722206e-03,
  -3.71587034e-02, -2.02951549e-02],
 [-7.24388931e+00,  1.60078887e+00, -1.21719395e+00, -1.24902052e+00,  1.12203725e-01, -4.22361344e-03,
  -3.61781339e-02, -1.90724962e-02],
 [-8.81126206e+00,  1.84379200e+00, -1.32167009e+00, -1.23122982e+00,  8.03125647e-02, -3.83299444e-03,
  -3.55848904e-02, -1.87743831e-02],
 [-1.00965349e+01,  2.03051170e+00, -1.35599182e+00, -1.22716147e+00,  6.12404869e-02, -3.33942428e-03,
  -3.59040754e-02, -1.86256224e-02],
 [-1.11788333e+01,  2.17839123e+00, -1.41891576e+00, -1.22422182e+00,  4.89576405e-02, -3.01857557e-03,
  -3.64202771e-02, -1.85852017e-02],
 [-1.22851068e+01,  2.29671016e+00, -1.44906542e+00, -1.20400128e+00,  4.71670274e-02, -2.83828626e-03,
  -3.62827876e-02, -1.86981450e-02],
 [-1.27356605e+01,  2.30056606e+00, -1.42734225e+00, -1.19733127e+00,  6.68000588e-02, -2.59166162e-03,
  -3.63586995e-02, -1.88868664e-02],
 [-1.30903417e+01,  2.31283408e+00, -1.41610518e+00, -1.20963730e+00,  7.66659934e-02, -2.35536771e-03,
  -3.65033290e-02, -1.90618197e-02],
 [-1.32423949e+01,  2.25836167e+00, -1.37332036e+00, -1.25568636e+00,  1.07476691e-01, -1.71854699e-03,
  -3.71862720e-02, -1.93386435e-02],
 [-1.34362021e+01,  2.10560073e+00, -1.16005530e+00, -1.23831333e+00,  1.59964239e-01, -1.71670376e-03,
  -3.68240642e-02, -1.97506832e-02],
 [-1.32465061e+01,  1.97197076e+00, -1.03485060e+00, -1.24802296e+00,  1.98166560e-01, -1.53341263e-03,
  -3.67862090e-02, -1.99904672e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 3.24254388, -0.15611814, -0.87007295, -1.6977342 ,  0.41166859, -0.00348531, -0.04875444, -0.02513915])
BETA_PGV = np.array([ 0.90273912,  0.89306009, -1.16750756, -1.50408279,  0.26572429, -0.0025565 , -0.04412223, -0.01994824])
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


class Taherian2025ModifiedV2Inland(GMPE):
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
