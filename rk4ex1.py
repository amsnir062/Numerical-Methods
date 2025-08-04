import numpy as np
import matplotlib.pyplot as plt

# Define the ODE dy/dx = f(x, y)
def f(x, y):
    return y - x**2 + 1

# Exact solution for comparison
def exact_solution(x):
    return (x + 1)**2 - 0.5 * np.exp(x)

# Runge-Kutta 4th Order Method
def runge_kutta_4(f, x0, y0, h, xn):
    n = int((xn - x0) / h)
    x_vals = [x0]
    y_vals = [y0]
    x, y = x0, y0
    
    for i in range(n):
        k1 = h * f(x, y)
        k2 = h * f(x + h/2, y + k1/2)
        k3 = h * f(x + h/2, y + k2/2)
        k4 = h * f(x + h, y + k3)
        
        y += (k1 + 2*k2 + 2*k3 + k4) / 6
        x += h
        x_vals.append(x)
        y_vals.append(y)
    
    return np.array(x_vals), np.array(y_vals)

# Initial conditions
x0 = 0
y0 = 0.5
h = 0.1
xn = 2

# Solve using RK4
x_vals, y_rk4 = runge_kutta_4(f, x0, y0, h, xn)

# Exact solution
y_exact = exact_solution(x_vals)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(x_vals, y_rk4, 'bo-', label='RK4 Approximation')
plt.plot(x_vals, y_exact, 'r--', label='Exact Solution')
plt.title("Solving ODE using Runge-Kutta 4th Order Method")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
plt.show()
# Print table of results
print(f"{'x':>6} | {'RK4 y':>10} | {'Exact y':>10} | {'Error':>10}")
print("-" * 42)
for x, y_rk, y_ex in zip(x_vals, y_rk4, y_exact):
    error = abs(y_rk - y_ex)
    print(f"{x:6.2f} | {y_rk:10.6f} | {y_ex:10.6f} | {error:10.6f}")
