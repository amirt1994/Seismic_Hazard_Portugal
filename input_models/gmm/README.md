# Ground-motion models

`final/` : GMM files used in the hazard calculations and the validation (copy of `data/gmm_files` of the GMM-testing-Portugal repository, latest version).

| file | class | model |
|---|---|---|
| `taherian_2025_inland.py`, `taherian_2025_offshore.py` | `Taherian2025Inland`, `Taherian2025Offshore` | Taherian 2025 (regression on EXSIM stochastic simulations; variance terms from Taherian et al. 2024) |
| `xana_2025_inland.py`, `xana_2025_offshore.py` | `Morgadoetal2026_inland`, `Morgadoetal2026_offshore` | Xana et al. 2026 |
| `kotha_2020.py` | `KothaEtAl2020ESHM20` | Kotha et al. 2020 (unmodified OpenQuake file) |

To use them in OpenQuake, copy the `.py` files into `openquake/hazardlib/gsim/` (the Kotha file is already part of the standard install; the Xana files must be saved under the module names `morgadoetal2026_inland.py` and `morgadoetal2026_offshore.py`).

`logic_trees/gmpe_logic_tree_all_models.xml` : the four models with equal weight (0.25) for the tectonic region types "Shallow Inland" and "Shallow offshore":
Taherian 2025, Xana et al. 2026, Kotha 2020 HighStress-Slow (`sigma_mu_epsilon` 1.35563, `c3_epsilon` 1.732051) and Kotha 2020 default (`c3_epsilon` 0, ESHM20 region 5 through the site model).
