# Assignment 2: Geostrophic Transport, Correlations, and Trends

This repository contains Yuxiang Luan's solution for Assignment 2 in Data
Analysis in Physical Oceanography (student ID BBF0104).

The analysis computes upper mid-ocean geostrophic transport from RAPID 26N
boundary hydrography, compares it with the published `TRANS_UMO` product, and
examines seasonal cycles, persistence, trend significance, and lead-lag
correlation.

## Contents

- `assignment2_analysis.py` reproduces the analysis, figures, and JSON summary.
- `correlation_trends/` contains the tested analysis functions.
- `tests/` contains the required cross-correlation and trend tests plus focused
  tests for seasonal and geostrophic calculations.
- `notebooks/demo.ipynb` presents the key saved results in a runnable notebook.
- `figures/` contains the seven figures used in the report.
- `assignment2_report.md` is the source report.
- `BBF0104yuxiangluan_assignment2_report.pdf` is the formatted submission report.

## Reproduce

```bash
python -m pip install -r requirements.txt
python assignment2_analysis.py
pytest -q
jupyter nbconvert --to notebook --execute notebooks/demo.ipynb \
  --output demo_executed.ipynb --output-dir .
```

The NetCDF source files are intentionally not committed. The analysis loads
them through AMOCatlas and caches them in `data/` when network access is
available.

