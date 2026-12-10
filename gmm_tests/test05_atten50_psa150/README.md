# TEST 5: Kotha shape (inland Mw>5, offshore Mw>6) + attenuation rate x0.5 beyond the last hinge + PSA/PGA x1.50 -> "Taherian 2025 modified test5"
All changes are relative to the first (original) EXSIM data / the Kotha-shape step-1 data, not to earlier tests.
- `build_data.py` (from the original ANN rock_avg files): selected rows = inland Mw>5 (5.5-8.5), offshore Mw>6 (6.5-8.5); others untouched (asserted).
  (1) Kotha shape (KothaEtAl2020ESHM20 c3_epsilon=0, region 5, Vs30 760, hypo 10 km): f=... = PGA x SA_K/PGA_K; offshore identical to the existing step-1 file (asserted).
  (2) effective attenuation rate beyond the last hinge (inland 100 km, offshore 115 km) x0.5: factor [A(R_h,f)/A(R,f)]^0.5 on all f=..., PGA, PGV.
  (3) f=... columns x(1+0.5 w(f)), w=1 up to 10 Hz, tapering to 0 at 50 Hz; PGA, PGV not lifted by (3).
- `fit.py` -> `new_gmm_coeffs_test5.json`, `fit_log.txt`: inland Mh 5.78, h0 19.27, h1 0.00; offshore Mh 6.59, h0 21.85, h1 5.74.
- `make_gmpe.py` -> `models_export/oq_gsim/taherian_2025_modified_test5_{inland,offshore}.py` (`Taherian2025ModifiedTest5Inland/Offshore`), installed in the OQ gsim folder.
- OQ run (only this GMM): `oq_psha_models/run_job_test5/` (calc 663); figures: `oq_psha_models/results_taherian2025_modified_v2/test5/`.
