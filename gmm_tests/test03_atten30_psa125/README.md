# TEST 3: attenuation rate -30 % beyond the last hinge and PSA/PGA +25 % (Mw > 6 only) -> "Taherian 2025 modified v2"

Base data: `test_kotha_shape_Mw6/data` (data behind the repo's Taherian 2025). `build_data.py` (rows with Mw > 6.0 only; Mw <= 6 bit-identical):
1. attenuation: for R > R_h (inland 100 km, offshore 115 km; the last hinge of Table 3-1) the effective attenuation rate (spreading slope + anelastic term, beta 3.5 km/s,
   Q inland max(500, 120 f^0.93), offshore max(800, 165 f^1.07)) is multiplied by 0.7: F(R,f) = [A(R_h,f)/A(R,f)]^0.3, continuous at R_h; R = sqrt(Rjb^2+10^2);
   PGA f_eff = 50 Hz, PGV 1 Hz.
2. PSA/PGA +25 %: every f=... column x (1 + 0.25 w(f)), w = 1 for f <= 10 Hz and ln(50/f)/ln(5) for 10-50 Hz (w(50 Hz) = 0), so SA(0.02 s) joins PGA smoothly. PGA, PGV not changed by this step.
   Median SA(0.1 s)/PGA of the Mw > 6 rows: 1.85 -> 2.31 (both regions).
Fit: `fit.py` (same as before), `fit_log.txt`, `new_gmm_coeffs_atten30_psa125.json` (h1 -> 0.00 inland, 1.01 offshore). GMPEs: `make_gmpe.py` ->
`models_export/oq_gsim/taherian_2025_modified_v2_{inland,offshore}.py` (classes `Taherian2025ModifiedV2Inland/Offshore`, installed in the OQ gsim folder; variance terms from Taherian 2024).
Model vs Taherian 2025 (inland): SA(0.1)/PGA at Mw 7: 2.26 vs 1.92 (R20), 2.15 vs 1.87 (R100); Mw 8: 2.42 vs 1.88; PGA at R20 unchanged, x1.2-1.4 at 100 km, x2.1-2.7 at 300 km.
OpenQuake run with only this GMM (calc 661): `oq_psha_models/run_job_modified_v2/`; UHS and figures: `oq_psha_models/results_taherian2025_modified_v2/`
(4 GMMs, linear period axis, new curve labelled "Taherian 2025"). 475-yr UHS SA(0.1)/PGA at Lisbon: 2.06 (previous test: 1.86; Kotha default 2.24; Xana 1.92; Kotha HS 2.55).
