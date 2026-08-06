# linear_simple.py — Thorough review and usage

This document reviews `linear_simple.py` (a small synthetic linear-regression demo), lists strengths, identifies gaps, summarizes fixes applied, and provides reproducible run instructions and suggested improvements.

Files

- `linear_simple.py` — demo script that generates synthetic data, fits `LinearRegression`, plots the fit, and prints metrics.

Quick summary

- Purpose: demonstrate linear regression on synthetic data and visualize the fitted line.
- What it does well: reproducible data generation, clear plotting, prints fit parameters and simple metrics (MSE, R²).

How the script works (high level)

1. Generate synthetic data: X ~ Uniform(0,2), y = 4 + 3*X + Gaussian noise
2. Fit `sklearn.linear_model.LinearRegression`
3. Plot original points and fitted regression line using `matplotlib`
4. Print the estimated slope/intercept, the known true parameters, the difference, MSE and R²

Strengths

- Reproducibility: `np.random.seed(42)` makes the demo deterministic.
- Readability: short, well-structured, easy to follow for newcomers.
- Visualization: labeled plot with legend and title.

Issues found and fixes applied

- Target shaping: The original script used `y` as shape `(n,1)` which led to downstream indexing errors when accessing `model.coef_` and `model.intercept_`. Fix: `y = y.ravel()` to use a 1-D target vector.
- Scalar indexing: Accessing `model.coef_[0][0]` caused an `IndexError` once `y` was 1-D; fix: use `float(model.coef_[0])` and `float(model.intercept_)` for safe scalar extraction.
- Plot bounds: Replaced fixed [0,2] bounds with `X.min()`/`X.max()` so plotting adapts to the dataset.
- Added explicit printing of the expected (true) line parameters and numeric differences for clarity.

Suggested improvements (prioritized)

- Add an `if __name__ == "__main__":` guard so the module can be imported without side-effects.
- Add a tiny CLI (argparse) to control `--seed`, `--n-samples`, `--noise-scale`, and `--save-fig` options.
- Compute and print confidence intervals or bootstrap estimates for slope/intercept to illustrate estimation uncertainty.
- Add a train/test split to demonstrate generalization (e.g., compute MSE on a holdout set).
- Save the figure to disk when `--save` is provided and make the plot non-blocking when run in notebooks.
- Add a brief docstring at the top describing inputs, outputs, and how to extend the demo.

Reproducible run instructions

From the workspace root, run:

```bash
python linear_regression/linear_simple.py
```

Requirements

```bash
pip install numpy matplotlib scikit-learn
```

Expected output (approx.)

- A matplotlib figure showing blue scatter points and a red regression line.
- Console prints similar to:

```
Approximated line equation: y = 4.03 + 2.99x
Expected line equation (used to generate data): y = 4.00 + 3.00x
Difference: intercept = 0.0300, slope = -0.0100
MSE: 0.98
R2: 0.75
```

(Exact numbers will vary slightly depending on the RNG and noise realization.)
