# Least-Squares Line Fit & Data Resolution Matrix

A Python script demonstrating **linear least-squares inversion** — fitting a straight line `y = ax + b` to observed data using the generalized inverse, and computing the **data-resolution matrix** to evaluate how well the model reproduces the data.

## Background

In discrete inverse theory, a linear forward problem is written as `d = Gm`, where `d` is the observed data, `G` is the design (kernel) matrix, and `m` is the model parameter vector. The least-squares solution is:

```
m = (GᵀG)⁻¹ Gᵀ d
```

Beyond just solving for the model parameters, the **data-resolution matrix**:

```
N = G (GᵀG)⁻¹ Gᵀ
```

reveals how the *predicted* data (`d_pred = Nd`) is formed as a weighted combination of the *observed* data. If `N` were the identity matrix, each predicted data point would depend only on its own observation. In practice, `N` shows how much "averaging" or "smearing" occurs across data points — a key diagnostic in inverse problems for understanding how trustworthy or independent each data point's prediction really is.

## What the Script Does

1. Defines `fit_line_and_resolution(x, y)`, which:
   - Builds the design matrix `G` (columns: `x` values and a column of ones, for the intercept)
   - Solves the normal equations for slope `a` and intercept `b`
   - Computes the data-resolution matrix `N`
   - Returns the predicted `y` values (`ŷ = Nd`)
2. Applies this to **two nearly identical datasets**:
   - Set 1: `y = [0.1, 1.0, 1.9]`
   - Set 2: `y = [0.1, 1.0, 1.8]` (only the last point differs)
3. Prints the fitted slope/intercept, the resolution matrix, and predicted values for both sets
4. Plots both datasets side by side — original points, the fitted line, and the predicted points — to visually compare how a small change in one data value shifts the fitted line

## Requirements

```bash
pip install numpy matplotlib
```

## Usage

```bash
python least_squares_line_fit_resolution.py
```

Running the script prints both fit results to the console and displays a two-panel comparison plot.

## Key Takeaway

Since the resolution matrix `N` depends only on the `x` values (not `y`), it is **identical for both datasets** — but the fitted line and predicted data differ noticeably because of the single changed `y` value. This highlights an important distinction in inverse theory: resolution (how data combines to form predictions) is a property of the experiment's geometry (`x` values), while the actual model estimate depends on the observed data itself.
