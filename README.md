# Inversion Theory: Global Optimization Methods

A collection of global optimization algorithms commonly used in geophysical inverse problems, implemented in Python. Includes both a **benchmark test-function study** (Genetic Algorithm and four variants of Simulated Annealing) and a **practical geophysical inversion example** (Self-Potential grid-search fitting).

## Background

Inversion theory seeks the model parameters that best explain observed data. Because the objective (misfit) surface in real geophysical problems is often non-convex — riddled with local minima — global (stochastic) optimization methods are widely used instead of purely gradient-based approaches. This repository implements and compares several of the most common ones, each tested on a standard non-convex benchmark function (Rastrigin-type) before being applied to real inversion data.

## Test Function

All five optimization scripts minimize (and can also maximize) the same benchmark:

```
f(x1, x2) = 20 + x1² − 10·cos(2πx1) + x2² − 10·cos(2πx2)
```

This is a 2D **Rastrigin function** — a classic non-convex test case with many local minima, used to evaluate how well an optimizer avoids getting trapped. The domain is `x1, x2 ∈ [0, 31]`. The global minimum is at `(0, 0)` with `f = 0`; the maximum over this domain occurs at the corner `(31, 31)` with `f = 1922`.

## Contents

### 1. `genetic_algorithm.py`
A binary-coded Genetic Algorithm (5-bit chromosomes per variable, roulette-wheel selection, single-point crossover, bit-flip mutation). Supports both minimization and maximization via a `mode` parameter.

### 2. `simulated_annealing.py`
Standard Simulated Annealing using the classic **Metropolis acceptance criterion**, with geometric cooling (`T ← α·T`).

### 3. `heat_bath_annealing.py`
Simulated Annealing using the **Heat Bath (Glauber) acceptance rule** instead of Metropolis — accepts new states with probability `1 / (1 + exp((E_new − E_old)/T))`, a smoother, symmetric alternative acceptance dynamic.

### 4. `fast_simulated_annealing.py`
**Fast Simulated Annealing (FSA)**, following Szu & Hartley: candidate steps are drawn from a Cauchy (Lorentzian) distribution — which has heavier tails than a Gaussian, allowing occasional large jumps — paired with an inverse-linear cooling schedule (`T_k = T0/(1+k)`), much faster than geometric cooling.

### 5. `very_fast_simulated_annealing.py`
**Very Fast Simulated Annealing (VFSA)**, based on Ingber's Adaptive Simulated Annealing: an exponential cooling schedule (`T_k = T0·exp(−c·k^(1/n))`) combined with a specialized generating function that produces large steps at high temperature and small steps as the search cools, scaled to the parameter bounds.

### 6. `sp_forward_model.py`
A practical geophysical inversion example: forward-models a **Self-Potential (SP)** anomaly from a point-pole source, then performs a **least-squares grid-search inversion** over source depth (`z`) and polarization angle (`θ`) to find the parameters that best match real observed field data (RMS-minimized).

## Requirements

```bash
pip install numpy matplotlib
```

## Usage

Each script is self-contained and runs directly:

```bash
python genetic_algorithm.py
python simulated_annealing.py
python heat_bath_annealing.py
python fast_simulated_annealing.py
python very_fast_simulated_annealing.py
python sp_forward_model.py
```

Scripts 1–5 print progress and final results for both minimization and maximization. `sp_forward_model.py` prints the best-fit depth/angle and produces comparison plots against the observed SP data.

## Results Summary (Benchmark Function)

| Method | Minimum found | Maximum found |
|---|---|---|
| Genetic Algorithm | f(0, 0) = 0 | f(31, 31) = 1922 |
| Simulated Annealing (Metropolis) | f(0, 0) = 0 | f(31, 31) = 1922 |
| Simulated Annealing (Heat Bath) | f(0, 0) = 0 | f(31, 31) = 1922 |
| Fast Simulated Annealing | f(0, 0) = 0 | f(31, 31) = 1922 |
| Very Fast Simulated Annealing | f(0, 0) = 0 | f(31, 31) = 1922 |

All five methods reliably recover the true global minimum and maximum, confirming the implementations are correctly avoiding the many local minima/maxima the Rastrigin surface introduces.

## Notes

This repository is intended as a study/reference set for global optimization techniques used in geophysical inversion — comparing acceptance rules (Metropolis vs. Heat Bath), step distributions (Gaussian vs. Cauchy vs. Ingber's generating function), and cooling schedules (geometric vs. inverse-linear vs. exponential), alongside a real applied inversion example (SP data fitting).
