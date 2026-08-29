"""
Genetic Algorithm (binary-coded) that can both MINIMIZE and MAXIMIZE:

    f(x1, x2) = 20 + x1^2 - 10*cos(2*pi*x1) + x2^2 - 10*cos(2*pi*x2)

Search domain: x1, x2 in [0, 31]  (5 bits per variable: 2^5 - 1 = 31)
"""

import random
import numpy as np

# ---------------------------------------------
# Objective function
# ---------------------------------------------
def objective(x1, x2):
    return (20 + x1**2 - 10 * np.cos(2 * np.pi * x1)
            + x2**2 - 10 * np.cos(2 * np.pi * x2))


# ---------------------------------------------
# Parameters
# ---------------------------------------------
BOUNDS = (0, 31)
BITS = 5
POP_SIZE = 40
GENERATIONS = 200
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02


# ---------------------------------------------
# Encoding / decoding
# ---------------------------------------------
def random_chromosome():
    return [random.randint(0, 1) for _ in range(BITS * 2)]


def bits_to_int(bits):
    val = 0
    for b in bits:
        val = (val << 1) | b
    return val


def decode(chromosome):
    x1 = bits_to_int(chromosome[:BITS])
    x2 = bits_to_int(chromosome[BITS:])
    return x1, x2


def fitness(chromosome, mode='min'):
    x1, x2 = decode(chromosome)
    val = objective(x1, x2)
    if mode == 'min':
        # GA always maximizes fitness -> invert for minimization
        return 1.0 / (1.0 + val)
    else:
        # f(x1, x2) is always >= 0, so it can be used as fitness directly
        return val


def is_better(new_val, old_val, mode):
    return new_val < old_val if mode == 'min' else new_val > old_val


# ---------------------------------------------
# GA operators
# ---------------------------------------------
def roulette_selection(population, fitnesses):
    total = sum(fitnesses)
    if total == 0:
        return random.choice(population)
    pick = random.uniform(0, total)
    running = 0.0
    for chrom, fit in zip(population, fitnesses):
        running += fit
        if running >= pick:
            return chrom
    return population[-1]


def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return parent1[:], parent2[:]


def mutate(chromosome):
    return [bit if random.random() > MUTATION_RATE else 1 - bit
            for bit in chromosome]


# ---------------------------------------------
# Main GA loop  (mode = 'min' or 'max')
# ---------------------------------------------
def genetic_algorithm(mode='min', verbose=True):
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best_chrom = population[0]
    best_val = objective(*decode(best_chrom))

    for gen in range(GENERATIONS):
        fitnesses = [fitness(c, mode) for c in population]

        for chrom in population:
            x1, x2 = decode(chrom)
            val = objective(x1, x2)
            if is_better(val, best_val, mode):
                best_val = val
                best_chrom = chrom

        new_population = []
        while len(new_population) < POP_SIZE:
            p1 = roulette_selection(population, fitnesses)
            p2 = roulette_selection(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1))
            if len(new_population) < POP_SIZE:
                new_population.append(mutate(c2))

        population = new_population

        if verbose and (gen % 40 == 0 or gen == GENERATIONS - 1):
            bx1, bx2 = decode(best_chrom)
            print(f"[{mode.upper()}] Gen {gen:4d}: best f = {best_val:.4f} "
                  f"at x1={bx1}, x2={bx2}")

    bx1, bx2 = decode(best_chrom)
    label = 'Minimum' if mode == 'min' else 'Maximum'
    print(f"\n=== Genetic Algorithm Result ({mode.upper()}) ===")
    print(f"Best x1 = {bx1}, x2 = {bx2}")
    print(f"{label} f(x1, x2) = {best_val:.6f}")
    return bx1, bx2, best_val


if __name__ == "__main__":
    genetic_algorithm(mode='min')
    genetic_algorithm(mode='max')
