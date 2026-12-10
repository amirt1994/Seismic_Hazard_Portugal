# TEST 4: attenuation rate beyond the last hinge -20 % and PSA/PGA +40 % (Mw > 6) -> "Taherian 2025 modified v3"

Same recipe as `test_atten30_psa125_Mw6` (TEST 3), different amounts:
- `build_data.py`: for Mw > 6 only, (1) effective attenuation rate beyond the last geometrical-spreading hinge (inland 100 km, offshore 115 km) reduced by 20 %
  (F = [A(R_h,f)/A(R,f)]^0.2, frequency dependent, = 1 at the hinge), (2) every f=... column x 1.40 up to 10 Hz, tapering linearly in ln f to x1.00 at 50 Hz
  (PGA and PGV not changed by this step). Mw <= 6 rows untouched (asserted). Median SA(0.1 s)/PGA for Mw > 6: 1.85 -> 2.59.
- `fit.py` -> `new_gmm_coeffs_atten20_psa140.json`, `fit_log.txt`. theta: inland Mh 5.70, h0 17.30, h1 0.00; offshore Mh 6.40, h0 19.98, h1 6.72.
- `make_gmpe.py` -> `models_export/oq_gsim/taherian_2025_modified_v3_{inland,offshore}.py` (`Taherian2025ModifiedV3Inland/Offshore`), installed in the OQ gsim folder.
- OQ run: `oq_psha_models/run_job_modified_v3/` (only this GMM); UHS figures in `oq_psha_models/results_taherian2025_modified_v2/atten20_psa140_Mw6/`.
Note: "first hinge" in the request was read as the same (last) hinge as in the previous tests.
