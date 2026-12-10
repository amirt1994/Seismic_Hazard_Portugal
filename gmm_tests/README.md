# GMM tests (Taherian 2025 regression model)

Each test refits the regression GMM on a modified version of the EXSIM synthetic data (ln Y = c0 + c1 M + c2 max(M-Mh,0) + (c3 + c4 (M-5)) ln R1 + c5 Rjb + c6 FM + c7 Z). Variance terms are always taken from Taherian et al. (2024). The EXSIM data files are large and are not stored here; each folder has the script that builds the modified data (`build_data*.py`), the fit (`fit*.py`), the GMM export (`make_gmpe.py`), the fitted coefficients (`new_gmm_coeffs_*.json`), the logs, the OpenQuake GMM files (`models_export/oq_gsim/`) and, for some tests, performance plots.

Common definitions (applied to the rows selected by the Mw threshold of each test):
* **Kotha shape:** PGA and PGV unchanged; every SA column = PGA of the same row x SA/PGA of Kotha et al. (2020) (ESHM20, c3_epsilon 0, region 5, Vs30 760 m/s, 10 km depth) for the same Mw and Rjb.
* **Attenuation change:** the effective attenuation rate (geometrical spreading + anelastic term) beyond the last hinge (inland 100 km, offshore 115 km) is changed by the given percentage, relative to the Kotha-shape data (x0.6 = 40 % reduction).
* **PSA/PGA change:** every SA column multiplied by 1 + u w(f), w = 1 up to 10 Hz and tapering to 0 at 50 Hz; PGA and PGV unchanged.

| test | folder | Mw range changed | attenuation rate | PSA/PGA |
|---|---|---|---|---|
| 1 | `test01_kotha_shape` | Mw > 6 | unchanged | Kotha shape |
| 2 | `test02_atten50` | Mw > 6 | -50 % | Kotha shape |
| 3 | `test03_atten30_psa125` | Mw > 6 | -30 % | +25 % |
| 4 | `test04_atten20_psa140` | Mw > 6 | -20 % | +40 % |
| 5 | `test05_atten50_psa150` | inland Mw > 5, offshore Mw > 6 | -50 % | +50 % |
| 6 | `test06_atten40_psa140` | inland Mw > 5, offshore Mw > 6 | -40 % | +40 % |
| 7 | `test07_atten40_psa140_nolift_Mw75` | as test 6 | -40 % | +40 %, but none for Mw > 7.5 |
| 8 | `test08_Mw8_psa0p8_att130` | as test 6 | -40 %, but +30 % (x1.30) for Mw > 7.5 | +40 %, but x0.80 for Mw > 7.5 |

The latest Taherian 2025 model in `input_models/gmm/final/` has the coefficients of test 8.

Notes: scripts keep the local file paths used when they were run; adjust the paths before re-running. `test06_atten40_psa140` also contains the comparison with the observed records (`validation_vs_observed/`) and response-spectra scripts used for the figures.
