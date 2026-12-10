# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 50 % (frequency-dependent: slope and
Q term). See test_attenuation_Mw6/build_data_attenuation.py. Not for production.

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

MH, H0, H1 = (5.65154416, 19.95265214, 0.00000017)
DEPTH_RANGE = (2.024, 29.729)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 5.88145809e+00, -4.70121493e-01, -8.12174383e-01, -1.94697286e+00,  4.77609424e-01, -1.74221687e-03,
  -4.99086517e-02, -2.49151671e-02],
 [ 6.27717139e+00, -4.81596762e-01, -8.28033866e-01, -1.94142685e+00,  4.60509186e-01, -2.43998521e-03,
  -4.78608798e-02, -2.40873289e-02],
 [ 6.39040440e+00, -5.01739465e-01, -8.64012234e-01, -1.91683254e+00,  4.67790272e-01, -2.68654543e-03,
  -4.61699058e-02, -2.38232989e-02],
 [ 6.24449852e+00, -4.83679934e-01, -8.77484569e-01, -1.87937074e+00,  4.72990304e-01, -2.95078924e-03,
  -4.40850864e-02, -2.34495407e-02],
 [ 5.64414497e+00, -3.93713771e-01, -8.74861782e-01, -1.84105166e+00,  4.76933576e-01, -2.94211624e-03,
  -4.26176979e-02, -2.29779017e-02],
 [ 4.32094050e+00, -1.67662305e-01, -8.91070506e-01, -1.79944155e+00,  4.36686339e-01, -3.24788848e-03,
  -4.16925495e-02, -2.26650034e-02],
 [ 3.64572771e-01,  4.67681797e-01, -9.74519353e-01, -1.62752105e+00,  3.17617795e-01, -3.50102132e-03,
  -3.91606515e-02, -2.11305397e-02],
 [-1.74181251e+00,  7.97833934e-01, -1.03071019e+00, -1.53933595e+00,  2.56891020e-01, -3.42352014e-03,
  -3.79467352e-02, -2.02920558e-02],
 [-5.64169937e+00,  1.39234060e+00, -1.26249604e+00, -1.40774839e+00,  1.65759941e-01, -2.83607031e-03,
  -3.68686514e-02, -1.90695153e-02],
 [-7.33779853e+00,  1.65536812e+00, -1.36879527e+00, -1.38070666e+00,  1.29064137e-01, -2.54570149e-03,
  -3.62459104e-02, -1.87714324e-02],
 [-8.71723388e+00,  1.85666998e+00, -1.40470448e+00, -1.36969614e+00,  1.06362361e-01, -2.13102263e-03,
  -3.65383687e-02, -1.86226779e-02],
 [-9.87003327e+00,  2.01540440e+00, -1.46841777e+00, -1.36140081e+00,  9.13812746e-02, -1.87042898e-03,
  -3.70321955e-02, -1.85822789e-02],
 [-1.10444327e+01,  2.14304110e+00, -1.49913609e+00, -1.33467190e+00,  8.70601941e-02, -1.75449608e-03,
  -3.68599069e-02, -1.86952630e-02],
 [-1.15200712e+01,  2.14907717e+00, -1.47786503e+00, -1.32372949e+00,  1.05728398e-01, -1.55237452e-03,
  -3.69017516e-02, -1.88840283e-02],
 [-1.18879414e+01,  2.16305779e+00, -1.46656594e+00, -1.33438973e+00,  1.14893016e-01, -1.34020845e-03,
  -3.70271828e-02, -1.90589854e-02],
 [-1.20306581e+01,  2.10692379e+00, -1.42342806e+00, -1.38002896e+00,  1.45504561e-01, -7.29567007e-04,
  -3.76792873e-02, -1.93358060e-02],
 [-1.22156669e+01,  1.94865465e+00, -1.20993116e+00, -1.35790369e+00,  1.98150101e-01, -7.72085164e-04,
  -3.72607079e-02, -1.97478473e-02],
 [-1.20004883e+01,  1.80918074e+00, -1.08474092e+00, -1.36667656e+00,  2.37093827e-01, -6.03694445e-04,
  -3.71937325e-02, -1.99876350e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 5.65434351e+00, -4.68141265e-01, -8.28312499e-01, -1.93495864e+00,  4.93664712e-01, -1.40439722e-03,
 -4.94553128e-02, -2.51389490e-02])
BETA_PGV = np.array([ 2.31206458e+00,  7.26488053e-01, -1.14098186e+00, -1.65532115e+00,  3.10310506e-01, -1.39947132e-03,
 -4.45003198e-02, -1.99481753e-02])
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


class Taherian2025ModifiedInland(GMPE):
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
