# -*- coding: utf-8 -*-
"""
TEST VERSION "Taherian 2025 modified": same model as Taherian 2025 (regression on the EXSIM simulations with the Kotha et al.
(2020) spectral shape for Mw > 6, variance terms from Taherian et al. 2024) but fitted to data in which, for Mw > 6, the attenuation
rate beyond the last hinge of the geometrical spreading (inland 100 km, offshore 115 km) was reduced by 50 % (frequency-dependent: slope and
Q term). See test_attenuation_Mw6/build_data_attenuation.py. Not for production.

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

MH, H0, H1 = (5.69181267, 22.13699813, 0.00000006)
DEPTH_RANGE = (2.051, 29.951)
SA_PERIODS = np.array([0.02      , 0.04      , 0.05      , 0.06666667, 0.1       , 0.125     , 0.2       , 0.25      , 0.4       ,
 0.5       , 0.625     , 0.76923077, 1.        , 1.25      , 1.49253731, 2.        , 3.125     , 4.        ])
BETA_SA = np.array([[ 4.06870977e+00,  2.44469054e-02, -8.93284154e-01, -1.77984230e+00,  3.45990839e-01, -2.12249033e-03,
  -4.40621223e-02, -4.72760220e-02],
 [ 4.31030009e+00,  4.11183730e-02, -9.15978680e-01, -1.76917952e+00,  3.19192670e-01, -2.39430040e-03,
  -4.13386347e-02, -4.56724121e-02],
 [ 4.34184044e+00,  3.34957435e-02, -9.71809546e-01, -1.74233359e+00,  3.26081356e-01, -2.54662001e-03,
  -3.99602739e-02, -4.46500260e-02],
 [ 4.09789011e+00,  6.66353050e-02, -1.01926618e+00, -1.70362226e+00,  3.33765340e-01, -2.74826354e-03,
  -3.84482083e-02, -4.33850419e-02],
 [ 3.41663601e+00,  1.70690525e-01, -1.07181882e+00, -1.67179037e+00,  3.46593886e-01, -2.72710273e-03,
  -3.76777975e-02, -4.19170159e-02],
 [ 2.05896540e+00,  4.04971384e-01, -1.11913591e+00, -1.63910220e+00,  3.12927979e-01, -3.05231860e-03,
  -3.70869397e-02, -4.12368848e-02],
 [-1.52138025e+00,  1.02566919e+00, -1.26143070e+00, -1.58201345e+00,  2.19152687e-01, -2.77609117e-03,
  -3.67070383e-02, -3.97018210e-02],
 [-3.20428588e+00,  1.30765594e+00, -1.32749551e+00, -1.56200870e+00,  1.79788941e-01, -2.36630914e-03,
  -3.67308791e-02, -3.90152035e-02],
 [-6.34500178e+00,  1.78907629e+00, -1.53778225e+00, -1.51458828e+00,  1.27878297e-01, -1.69915271e-03,
  -3.72390568e-02, -3.81675940e-02],
 [-7.72595151e+00,  1.99805064e+00, -1.61381947e+00, -1.51228015e+00,  1.05686244e-01, -1.47567208e-03,
  -3.71013868e-02, -3.80770840e-02],
 [-8.79218340e+00,  2.14458711e+00, -1.61010136e+00, -1.52339332e+00,  9.55313378e-02, -1.12583029e-03,
  -3.78822303e-02, -3.81509402e-02],
 [-9.67772018e+00,  2.25441692e+00, -1.63105278e+00, -1.53145166e+00,  8.99467355e-02, -9.24438296e-04,
  -3.81271118e-02, -3.82743011e-02],
 [-1.05503831e+01,  2.32257425e+00, -1.60245377e+00, -1.51746740e+00,  9.52201012e-02, -9.01481752e-04,
  -3.81911654e-02, -3.85666369e-02],
 [-1.07937407e+01,  2.28050695e+00, -1.52802005e+00, -1.51317153e+00,  1.20186958e-01, -7.70177310e-04,
  -3.81319921e-02, -3.88621695e-02],
 [-1.09979053e+01,  2.26047206e+00, -1.47543130e+00, -1.52821206e+00,  1.33149047e-01, -6.10024250e-04,
  -3.83633688e-02, -3.91079856e-02],
 [-1.09066844e+01,  2.15458586e+00, -1.36990841e+00, -1.57807579e+00,  1.68519569e-01, -7.67400903e-05,
  -3.89457861e-02, -3.94528405e-02],
 [-1.09053912e+01,  1.94820258e+00, -1.08421009e+00, -1.55027484e+00,  2.23758186e-01, -2.14898303e-04,
  -3.83615402e-02, -3.99331727e-02],
 [-1.06298148e+01,  1.79149291e+00, -9.35212995e-01, -1.55415042e+00,  2.63591366e-01, -9.27369770e-05,
  -3.85410565e-02, -4.01745654e-02]])          # (n_periods, 8): c0..c7
BETA_PGA = np.array([ 3.91629056e+00,  8.56986492e-03, -9.26339299e-01, -1.77602691e+00,  3.72139867e-01, -1.93989081e-03,
 -4.40257819e-02, -4.56307651e-02])
BETA_PGV = np.array([ 2.41548765e+00,  9.77553164e-01, -1.23297766e+00, -1.77988326e+00,  2.55113230e-01, -8.84973353e-04,
 -4.44408939e-02, -3.96021910e-02])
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


class Taherian2025ModifiedOffshore(GMPE):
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
