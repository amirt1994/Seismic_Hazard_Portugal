# Seismic Hazard Portugal

Probabilistic seismic hazard assessment for mainland Portugal with OpenQuake: input models, ground-motion model (GMM) tests and validation, hazard curves, uniform hazard spectra (UHS), hazard maps and disaggregation.

## Structure

| Folder | Content |
|---|---|
| `input_models/` | source model, site model, GMMs (final versions) and GMM logic trees |
| `validation/` | comparison of the GMMs with each other and with observed records (inland and offshore); `validation/gmm_tests/` holds the successive test versions of the Taherian GMM (data-build, fit and export scripts, coefficients, GMM files, performance plots) |
| `results/` | UHS, hazard maps, hazard curves and disaggregation, for different IMs, return periods and locations (to be added) |

## Software

OpenQuake engine 3.23.1 (Python).

Author: Amir Taherian
