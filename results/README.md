# Results

OpenQuake classical PSHA for 11 sites (cities) in Portugal, 50-year investigation time, ESHM20-based source model (`input_models/`), site model with Vs30 = 800 m/s and ESHM20 region 5. Return periods 475 and 2475 years (probability of exceedance 9.99 % and 2.00 % in 50 years). SA in g.

| folder | content | status |
|---|---|---|
| `uhs/` | uniform hazard spectra (figures for all cities and per city, csv) | available for the baseline GMMs and Taherian tests 2 to 6 |
| `hazard_curves/` | mean hazard curves (probability of exceedance in 50 years vs level) by IM and city, csv | available for the same runs |
| `hazard_maps/` | hazard maps for different IMs and return periods | to be added |
| `disaggregation/` | disaggregation for different IMs, locations and return periods | to be added |

## Runs included

* `baseline_models`: four GMMs run together in one job, each with its own results: Kotha 2020 HighStress-Slow, Kotha 2020 default (ESHM20 region 5), Xana et al. 2026 and the first version of Taherian 2025 (before the tests in `validation/gmm_tests/`).
* `taherian_tests/test02 ... test06`: one job per test version of the Taherian GMM (see `validation/gmm_tests/README.md`), the other three GMMs are drawn for comparison from the baseline run. **In these folders the orange curve labelled "Taherian 2025" is the test version of that folder, not the final model.**
* `taherian_tests/comparison_of_tests`: UHS of several test versions in one figure.

Not yet run: tests 7 and 8, and the final Taherian 2025 model (= test 8, `input_models/gmm/final/`). Results for the final model will be added to this folder.

## File names

* `UHS_475yr_all_cities.png`, `UHS_2475yr_all_cities.png`: UHS of all cities (Setubal and Braganca are left out of the figures, they remain in the csv).
* `per_city/UHS_<city>.png`: 475 and 2475 yr UHS of one city.
* `uhs_all.csv`, `uhs_all_gmms.csv`: UHS values (columns: city, lon, lat, gmm, return_period, poe_50y, imt, period_s, sa_g).
* `mean_hazard_curves*.csv`: columns city, gmm, imt, level_g, poe_50yr.
