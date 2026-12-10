# -*- coding: utf-8 -*-
"""Builds the OpenQuake GSIM files + coefficient tables of the TEST models (fitted on the Kotha-shape data) into ./models_export,
by running a patched copy of new_gmm_regression/export_final_models.py (same template/format as the Taherian 2025 export).
Nothing outside this folder is written."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = r"D:\My projects\my thesis\PhD\Thesis\Chapter 1\gm data-2025\new_gmm_regression"
src = open(os.path.join(ORIG, 'export_final_models.py'), encoding='utf-8').read()


def rep(a, b):
    global src
    assert a in src, a[:70]
    src = src.replace(a, b, 1)


rep("HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = r'{ORIG}'")
rep(r'EXPORT = r"D:\My projects\my thesis\PhD\Thesis\Chapter 1\gm data-2025\final_models_export"',
    f"EXPORT = r'{os.path.join(HERE, 'models_export')}'")
rep("SRC_JSON = os.path.join(HERE, 'new_gmm_coeffs_rockavg_smooth.json')", f"SRC_JSON = r'{os.path.join(HERE, 'new_gmm_coeffs_kothashape.json')}'")
rep("(reference Vs30 760 m/s, no site term).  PROVISIONAL.",
    "(reference Vs30 760 m/s, no site term).  TEST MODEL - NOT FOR PRODUCTION.\n\nTEST: the training data are the revised simulations with the PSA/PGA spectral shape of every Mw > 6 row replaced\nby the Kotha et al. (2020) shape (KothaEtAl2020ESHM20, c3_epsilon=0, region 5, Vs30 760, depth 10 km); PGA and\nPGV unchanged; Mw <= 6 unchanged.  See test_kotha_shape_Mw6/build_data.py.")
rep("'TaherianRegSmooth2026Inland', 'inland', 'inland_rock_avg.csv.gz'", "'TaherianKothaShapeTest2026Inland', 'inland', 'inland_rock_avg_kothashape_Mw6.csv.gz'")
rep("'TaherianRegSmooth2026Offshore', 'offshore', 'offshore_rock_avg.csv.gz'", "'TaherianKothaShapeTest2026Offshore', 'offshore', 'offshore_rock_avg_kothashape_Mw6.csv.gz'")
rep('f"taherian_2026_{key}.py"', 'f"taherian_kothashape_test_{key}.py"')
a = src.index("# ------------------------------------------------------------------ fitting script + figure")
src = src[:a] + f"""import shutil as _sh
for _f in ('fit_kothashape.py', 'build_data.py'):
    _sh.copy(os.path.join(r'{HERE}', _f), os.path.join(EXPORT, 'fitting', _f))
print('export done ->', EXPORT)
"""
exec(compile(src, 'export_final_models_patched', 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, 'make_export.py')})
