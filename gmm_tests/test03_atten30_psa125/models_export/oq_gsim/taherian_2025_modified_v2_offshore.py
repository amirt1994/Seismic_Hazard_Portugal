# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified v2": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6 only, (1) the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 30 % (frequency-dependent: slope and
Q term) and (2) the PSA/PGA ratios were increased by 25 % (tapering to 0 between 10 and 50 Hz). See test_atten30_psa125_Mw6/build_data.py.
Not for production.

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

MH, H0, H1 = (5.74234180, 20.88110756, 1.01119312)
DEPTH_RANGE = (2.051, 29.951)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 2.53934660e+00,  2.47627218e-01, -9.07961939e-01, -1.66796314e+00,  2.87869822e-01, -3.16642308e-03,
  -4.36661341e-02, -4.72757986e-02],
 [ 2.70969652e+00,  2.81330677e-01, -8.93252593e-01, -1.65798838e+00,  2.58533033e-01, -3.44933138e-03,
  -4.09328781e-02, -4.56728447e-02],
 [ 2.72629373e+00,  2.77532266e-01, -9.40035627e-01, -1.63141110e+00,  2.64952107e-01, -3.60342446e-03,
  -3.95233477e-02, -4.46506527e-02],
 [ 2.46319155e+00,  3.15514700e-01, -9.76396294e-01, -1.59282617e+00,  2.72106515e-01, -3.80957740e-03,
  -3.79727216e-02, -4.33859115e-02],
 [ 1.74646373e+00,  4.27041601e-01, -1.01418603e+00, -1.55972505e+00,  2.84100767e-01, -3.80397781e-03,
  -3.71570620e-02, -4.19182150e-02],
 [ 4.00750132e-01,  6.59879004e-01, -1.05869928e+00, -1.52838821e+00,  2.50272014e-01, -4.12986928e-03,
  -3.65944516e-02, -4.12380335e-02],
 [-3.15242639e+00,  1.27734136e+00, -1.19246814e+00, -1.47471333e+00,  1.55867518e-01, -3.85401155e-03,
  -3.63064513e-02, -3.97028326e-02],
 [-4.77922855e+00,  1.55141945e+00, -1.25366827e+00, -1.46007706e+00,  1.17958847e-01, -3.39870571e-03,
  -3.63915470e-02, -3.90161902e-02],
 [-7.71226955e+00,  2.00251914e+00, -1.45646861e+00, -1.43106306e+00,  7.29939785e-02, -2.54395077e-03,
  -3.70316534e-02, -3.81685853e-02],
 [-9.02972847e+00,  2.20203370e+00, -1.52987053e+00, -1.43419018e+00,  5.29813368e-02, -2.26283376e-03,
  -3.69500501e-02, -3.80780636e-02],
 [-1.00551951e+01,  2.34258078e+00, -1.52479690e+00, -1.44877390e+00,  4.44939083e-02, -1.87133226e-03,
  -3.77714169e-02, -3.81519320e-02],
 [-1.09113725e+01,  2.44777311e+00, -1.54577854e+00, -1.45887562e+00,  4.02349667e-02, -1.64232454e-03,
  -3.80458218e-02, -3.82752876e-02],
 [-1.17522075e+01,  2.51168035e+00, -1.51942393e+00, -1.44781349e+00,  4.70499450e-02, -1.58467751e-03,
  -3.81160849e-02, -3.85676325e-02],
 [-1.19842809e+01,  2.46813753e+00, -1.44896447e+00, -1.44427713e+00,  7.31238542e-02, -1.43494654e-03,
  -3.80359556e-02, -3.88632007e-02],
 [-1.21885238e+01,  2.44813415e+00, -1.39859771e+00, -1.45914124e+00,  8.65996281e-02, -1.26690070e-03,
  -3.82641544e-02, -3.91090349e-02],
 [-1.21158358e+01,  2.34449171e+00, -1.29774640e+00, -1.50655633e+00,  1.22459573e-01, -7.34211008e-04,
  -3.88302821e-02, -3.94539355e-02],
 [-1.21145844e+01,  2.14032712e+00, -1.01993469e+00, -1.48049501e+00,  1.78839604e-01, -8.43441207e-04,
  -3.81700791e-02, -3.99343800e-02],
 [-1.18503297e+01,  1.98601273e+00, -8.75403258e-01, -1.48392489e+00,  2.19009380e-01, -7.13863882e-04,
  -3.83000310e-02, -4.01758457e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 2.38456321,  0.2312599 , -0.94409887, -1.66282698,  0.31429738, -0.00298933, -0.04359712, -0.04563055])
BETA_PGV = np.array([ 1.21001002e+00,  1.14971877e+00, -1.23669021e+00, -1.69142757e+00,  2.09303608e-01, -1.65795472e-03,
 -4.43322199e-02, -3.96019367e-02])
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


class Taherian2025ModifiedV2Offshore(GMPE):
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
