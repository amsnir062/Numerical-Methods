import numpy as np
import matplotlib.pyplot as plt

# Define the function dy/dx = f(x, y)
def f(x, y):
    return x + y

# RK4 Method Implementation
def runge_kutta_4(f, x0, y0, h, xn):
    n = int((xn - x0) / h)
    x_values = [x0]
    y_values = [y0]

    x = x0
    y = y0
    for i in range(n):
        k1 = h * f(x, y)
        k2 = h * f(x + h/2, y + k1/2)
        k3 = h * f(x + h/2, y + k2/2)
        k4 = h * f(x + h, y + k3)

        y += (k1 + 2*k2 + 2*k3 + k4) / 6
        x += h

        x_values.append(x)
        y_values.append(y)

    return np.array(x_values), np.array(y_values)

# Initial Conditions
x0 = 0
y0 = 1
h = 0.1
xn = 2

# Compute solution
x_vals, y_vals = runge_kutta_4(f, x0, y0, h, xn)

# Plotting the result
plt.figure(figsize=(8, 5))
plt.plot(x_vals, y_vals, label="RK4 Approximation", color='blue', marker='o')
plt.title("Solution of dy/dx = x + y using RK4")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
plt.show()
