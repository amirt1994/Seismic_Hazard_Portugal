# TEST: Kotha spectral shape for Mw > 6 in the revised simulation data, and the regression models refitted on it

Purpose: test what happens to the Taherian 2025 regression when the PSA/PGA spectral shape of the large-magnitude simulations follows
Kotha et al. (2020). **Test only, not for production.**

## What was changed (build_data.py)
Source: `ANN-Ground-Motion-Model-for-Western-Iberia-main/ANN/{inland,offshore}_rock_avg.csv.gz` (untouched).
For every row with **Mw > 6.0** (Mw 6.5, 7, 7.5, 8, 8.5; Mw 6.0 itself is not modified):
* `PGA` (the 100 Hz value) is unchanged; `PGV` is unchanged (it is not a spectral ordinate, so no ratio was applied);
* every `f=...` column (0.25-50 Hz, 18 columns) becomes `PGA_row * SA_Kotha(T=1/f; Mw, Rjb) / PGA_Kotha(Mw, Rjb)`.
Kotha model: `KothaEtAl2020ESHM20(c3_epsilon=0)`, ESHM20 region 5, Vs30 760 m/s, hypo_depth 10 km (the `Depth` column of the revised files is
stale), median, same model for inland and offshore. Rows with Mw <= 6 are bit-identical to the source (checked).
Rows modified: inland 176,500 of 459,919; offshore 176,610 of 460,029. The ratios used are in `data/kotha_psa_over_pga_ratios_*.csv`
(one row per unique Mw, Rjb); after modification max |ln(psa/pga) - ln(Kotha ratio)| = 4e-16.
Mean change of PSA over modified rows (ln units): long periods up (inland +0.3 to +0.7, offshore +0.5 to +1.35 at 0.25-5 Hz), short periods down
(inland -0.2 to -0.3 at 15-25 Hz, offshore -0.3 to -0.4).

## Refit (fit_kothashape.py)
Identical to `final_models_export/fitting/fit_new_gmm_rockavg_smooth.py` (same functional form, 15% held-out events, seed 21), only the
input files and output names differ. Log: `fit_log.txt`; coefficients: `new_gmm_coeffs_kothashape.json`; held-out sets `heldout_kothashape_*.npz`.
| | Mh | h0 | h1 | PGA R2 | held-out PGA rms | SA(1 s) R2 |
|---|---|---|---|---|---|---|
| inland (Taherian 2025: 5.715, 14.639, 2.642) | 5.62 | 15.21 | 1.83 | 0.900 | 0.82 | 0.950 |
| offshore (Taherian 2025: 5.750, 18.811, 4.326) | 5.69 | 18.96 | 3.52 | 0.792 | 1.20 | 0.902 |
The three shape parameters are common to all IMs, so PGA coefficients also change a little although PGA data are unchanged (PGA test/2025 ratio 0.96-1.03 over Mw 5-8.5, Rjb 20-100 km).

## Exported models (models_export/)
`oq_gsim/taherian_kothashape_test_inland.py` (class `TaherianKothaShapeTest2026Inland`) and `..._offshore.py` (`TaherianKothaShapeTest2026Offshore`):
same OpenQuake format as `taherian_2026_*.py` (own class names, so they can sit in the gsim folder next to the Taherian 2025 models; **not installed**).
Also `coefficients/` (csv per region; `coefficients_smooth_rockavg.json` is the test json under the name the numpy reference evaluator expects),
`reference_numpy/newgmm_smooth.py`, `fitting/` (copies of the scripts). Built by `make_export.py`.

## Comparison (compare_models.py -> figures/, shape_check.txt)
Test model vs Taherian 2025 vs Kotha (region 5, c3_epsilon=0): `figures/response_spectra_*.png` (Mw 6.5/7/7.5, Rjb 20/50/100 km) and
`figures/magnitude_scaling_*.png` (SA 0.2 s, SA 1 s). Shape check: rms over T 0.02-3 s of ln[(SA/PGA) model / (SA/PGA) Kotha]:
| Mw | inland 2025 -> test | offshore 2025 -> test |
|---|---|---|
| 6.5 (Rjb 50) | 0.21 -> 0.11 | 0.42 -> 0.20 |
| 7.0 | 0.26 -> 0.08 | 0.47 -> 0.12 |
| 7.5 | 0.32 -> 0.06 | 0.53 -> 0.06 |
| 8.0 | 0.38 -> 0.06 | 0.59 -> 0.10 |
The refit reproduces the Kotha shape well from Mw 7 up (rms 0.05-0.12 ln), less well just above Mw 6 (0.11-0.24), because the data shape changes abruptly at Mw 6
(rows at Mw <= 6 keep the original shape) and the regression has only a smooth bilinear magnitude term.
Absolute levels stay the simulation levels: PGA is unchanged, so the test model's PSA sits well above Kotha at all periods (the shape follows Kotha, the level does not).
