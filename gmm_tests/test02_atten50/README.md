# TEST 2: attenuation rate beyond the last geometrical-spreading hinge reduced by 50 % (Mw > 6) -> "Taherian 2025 modified"

Base data: `test_kotha_shape_Mw6/data` (revised EXSIM data with the Kotha PSA/PGA shape for Mw > 6 = the data behind the repo's Taherian 2025).
`build_data_attenuation.py` multiplies every `f=...`, PGA and PGV value of rows with Mw > 6.0 (Mw <= 6 untouched) by
F(R,f) = [A(R_h,f)/A(R,f)]^0.5 for R > R_h, where A = R^n exp(-pi f R / (Q(f) beta)) is the path term of Table 3-1 (beta 3.5 km/s;
inland n = -1.57 beyond R_h = 100 km, Q = max(500, 120 f^0.93); offshore n = -1.5 beyond R_h = 115 km, Q = max(800, 165 f^1.07)).
i.e. beyond the last hinge the whole effective attenuation rate d lnA/d lnR (slope + anelastic term, frequency dependent) is halved; F = 1 at R_h.
Approximations: R = sqrt(Rjb^2 + 10^2); PGA uses f = 50 Hz, PGV f = 1 Hz; PSA(f) scaled like FAS(f); duration and kappa unchanged.
Changed rows: inland 37,323 (Rjb > 100 km), offshore 36,732 (Rjb > 115 km); median PGA increase beyond the hinge x4.8 inland, x2.7 offshore
(max x48 and x9).

Refit: `fit_atten50.py` (identical to the Kotha-shape fit script, new input), log `fit_log.txt`, coefficients `new_gmm_coeffs_atten50.json`.
The nonlinear parameter h1 went to its lower bound 0 in both regions (Mh 5.65 / 5.69, h0 19.95 / 22.14 km).
`make_gmpe.py` writes the OpenQuake GSIMs into `models_export/oq_gsim/`: `Taherian2025ModifiedInland` and `Taherian2025ModifiedOffshore`
(repo Taherian 2025 file structure; only MH/H0/H1 and BETA arrays replaced, variance terms from Taherian et al. 2024 unchanged).
The builder was verified by rebuilding the repo model from the Kotha-shape fit: identical (diff 0). Installed in the OQ gsim folder as
`taherian_2025_modified_{inland,offshore}.py`.

Modified / Taherian 2025 median ratio (PGA | SA 1 s), hypo_depth 12 km: inland Mw 7: R100 1.39|1.23, R200 2.13|1.53, R400 5.25|2.41;
Mw 8: R100 1.77|1.36, R400 8.90|3.10; offshore Mw 7: R100 1.21|1.13, R200 1.60|1.41, R400 2.71|2.08. R <= 50 km changes by < 10-15 %.
Because the distance term of the regression is shared by all magnitudes, the change also leaks into Mw <= 6 at long distance (inland Mw 5.5, R400: x2.3).
UHS of the OpenQuake run with only this GMM: `oq_psha_models/results_taherian2025_modified/`.
