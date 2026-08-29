import numpy as np
from matplotlib import pyplot as plt


def fit_line_and_resolution(x, y):
    """
    Least-squares fit of y = a*x + b
    Returns: a, b, data-resolution matrix N, and predicted y
    """
    # Converts the ordinary Python lists into NumPy arrays.
    x = np.asarray(x, dtype=float) #dtype=float makes sure the numbers are treated as floating-point.
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    # Design kernel matrix G  (columns: x and ones)
    G = np.column_stack((x, np.ones_like(x)))

    # Normal-equation solution: m = (GᵀG)⁻¹ Gᵀ d
    GtG = G.T @ G # G.T = transpose of G and @ means matrix multiplication.
    GtG_inv = np.linalg.inv(GtG)
    m = GtG_inv @ G.T @ y  # {m} = (G^T G)^{-1} (G^T)y [y=d]
# m = [a, b]ᵀ
    a, b = m.flatten() #.flatten() converts the column vector into a 1-D array.

    # Data-resolution matrix N = G (GᵀG)⁻¹ Gᵀ
    N = G @ GtG_inv @ G.T #This matrix shows how the original data are averaged to produce the predicted data.

    # Predicted data
    y_pred = G @ m #Calculates the y(=d) values predicted

    return a, b, N, y_pred

# Set 1
x1 = [-1.0, 0.0, 1.0]
y1 = [0.1, 1.0, 1.9]

a1, b1, N1, yhat1 = fit_line_and_resolution(x1, y1)

print(" Data Set 1 ")
print(f"a = {a1:.6f}")
print(f"b = {b1:.6f}")
print("Data-resolution matrix N =")
print(np.round(N1, 6))
print("Predicted y =", yhat1.flatten())
print()

# Set 2
x2 = [-1.0, 0.0, 1.0]
y2 = [0.1, 1.0, 1.8]

a2, b2, N2, yhat2 = fit_line_and_resolution(x2, y2)

print(" Data Set 2 ")
print(f"a = {a2:.6f}")
print(f"b = {b2:.6f}")
print("Data-resolution matrix N =")
print(np.round(N2, 6))
print("Predicted y =", yhat2.flatten())

# Plotting
x_line = np.linspace(-1.2, 1.2, 100)

plt.figure(figsize=(11, 4))

# Left graph - Set 1
plt.subplot(1, 2, 1)
plt.scatter(x1, y1, color='red', s=70, label='Original points')
plt.plot(x_line, a1*x_line + b1, 'b-', label=f'y = {a1:.2f}x + {b1:.2f}')
plt.scatter(x1, yhat1, color='green', marker='x', s=90, label='Predicted points')
plt.title('Set 1 (y = 0.1, 1.0, 1.9)')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

# Right graph - Set 2
plt.subplot(1, 2, 2)
plt.scatter(x2, y2, color='red', s=70, label='Original points')
plt.plot(x_line, a2*x_line + b2, 'b-', label=f'y = {a2:.2f}x + {b2:.2f}')
plt.scatter(x2, yhat2, color='green', marker='x', s=90, label='Predicted points')
plt.title('Set 2 (y = 0.1, 1.0, 1.8)')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.show()




