"""
Simulated Annealing using the Heat Bath (Glauber) acceptance rule,
which can both MINIMIZE and MAXIMIZE:

    f(x1, x2) = 20 + x1^2 - 10*cos(2*pi*x1) + x2^2 - 10*cos(2*pi*x2)

Search domain: x1, x2 in [0, 31]

Acceptance probability (heat bath / Glauber dynamics):
    p_accept = 1 / (1 + exp((E_new - E_old) / T))
where E is the "energy" being minimized: E = f for minimization,
E = -f for maximization (so that lower E always means a better f).
"""

import random
import numpy as np

BOUNDS = (0, 31)


def objective(x1, x2):
    return (20 + x1**2 - 10 * np.cos(2 * np.pi * x1)
            + x2**2 - 10 * np.cos(2 * np.pi * x2))


def energy(val, mode):
    return val if mode == 'min' else -val


def is_better(new_val, old_val, mode):
    return new_val < old_val if mode == 'min' else new_val > old_val


def random_point():
    return (random.uniform(*BOUNDS), random.uniform(*BOUNDS))


def neighbor(x, step):
    x1, x2 = x
    nx1 = float(np.clip(x1 + random.uniform(-step, step), *BOUNDS))
    nx2 = float(np.clip(x2 + random.uniform(-step, step), *BOUNDS))
    return (nx1, nx2)


def heat_bath_probability(E_new, E_old, T):
    z = np.clip((E_new - E_old) / T, -500, 500)
    return 1.0 / (1.0 + np.exp(z))


def heat_bath_annealing(mode='min', T0=100.0, T_min=1e-4, alpha=0.95,
                         iter_per_temp=50, step=2.0):
    current = random_point()
    current_val = objective(*current)
    best, best_val = current, current_val

    T = T0
    while T > T_min:
        for _ in range(iter_per_temp):
            candidate = neighbor(current, step)
            cand_val = objective(*candidate)

            E_new = energy(cand_val, mode)
            E_old = energy(current_val, mode)
            p_accept = heat_bath_probability(E_new, E_old, T)

            if random.random() < p_accept:
                current, current_val = candidate, cand_val
                if is_better(cand_val, best_val, mode):
                    best, best_val = candidate, cand_val

        T *= alpha

    label = 'Minimum' if mode == 'min' else 'Maximum'
    print(f"\n=== Simulated Annealing (Heat Bath / Glauber) Result ({mode.upper()}) ===")
    print(f"Best x1 = {best[0]:.4f}, x2 = {best[1]:.4f}")
    print(f"{label} f(x1, x2) = {best_val:.6f}")
    return best, best_val


if __name__ == "__main__":
    heat_bath_annealing(mode='min')
    heat_bath_annealing(mode='max')
