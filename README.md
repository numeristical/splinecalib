# splinecalib

Probability calibration for machine learning models using penalized cubic splines.

`SplineCalib` fits a smoothing spline (a penalized logistic regression on a natural cubic spline basis) that maps a model's raw scores to well-calibrated probabilities. The amount of smoothing is chosen automatically by cross-validation. It works for binary and multiclass problems.

## Installation

```bash
pip install splinecalib
```

## Usage

```python
from splinecalib import SplineCalib

# preds_calib: model scores on a held-out calibration set; y_calib: true labels
sc = SplineCalib()
sc.fit(preds_calib, y_calib)

# map new model scores to calibrated probabilities
calibrated_probs = sc.calibrate(preds_test)

# plot the fitted calibration curve
sc.show_calibration_curve()
```

`SplineCalib` is also available from the [ml_insights](https://github.com/numeristical/introspective) package as `ml_insights.SplineCalib`.

## Development

The compiled module is generated from its Cython source (`splinecalib/loss_fun_c.pyx`) at build time, so a C compiler is needed to build from source.

```bash
pip install . --group test   # build and install, plus test dependencies
pytest                       # run the tests against the installed package
python -m build              # build an sdist and wheel into dist/
```

Run `pytest` rather than `python -m pytest`: the latter puts the repository root on the import path, so the uncompiled `splinecalib/` source folder would shadow the installed package.

### Releasing

Releases are built and published by GitHub Actions (`.github/workflows/release.yml`); nothing is uploaded from a local machine.

1. Update `__version__` in `splinecalib/__init__.py` and merge to `main`.
2. Tag the merged commit and push the tag:
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```
3. The workflow checks that the tag matches `__version__`, builds and tests wheels for Linux, macOS and Windows (Python 3.10–3.14), uploads them to PyPI via trusted publishing, and creates a GitHub Release.

To test the wheel builds without publishing, run the `release` workflow by hand from the Actions tab.
