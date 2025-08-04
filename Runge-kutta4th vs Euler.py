import numpy as np
import matplotlib.pyplot as plt

# Differential equation dy/dx = x + y
def f(x, y):
    return x + y

# Exact solution: y(x) = 2e^x - x - 1
def exact_solution(x):
    return 2 * np.exp(x) - x - 1

# Euler Method
def euler(f, x0, y0, h, xn):
    x_values = [x0]
    y_values = [y0]
    x = x0
    y = y0
    while x < xn:
        y += h * f(x, y)
        x += h
        x_values.append(x)
        y_values.append(y)
    return x_values, y_values

# Runge-Kutta 4th Order Method
def rk4(f, x0, y0, h, xn):
    x_values = [x0]
    y_values = [y0]
    x = x0
    y = y0
    while x < xn:
        k1 = h * f(x, y)
        k2 = h * f(x + h/2, y + k1/2)
        k3 = h * f(x + h/2, y + k2/2)
        k4 = h * f(x + h, y + k3)

        y += (1/6)*(k1 + 2*k2 + 2*k3 + k4)
        x += h
        x_values.append(x)
        y_values.append(y)
    return x_values, y_values

# Parameters
x0 = 0
y0 = 1
h = 0.1
xn = 2

# Solve using both methods
x_euler, y_euler = euler(f, x0, y0, h, xn)
x_rk4, y_rk4 = rk4(f, x0, y0, h, xn)

# Exact solution
x_exact = np.linspace(x0, xn, 200)
y_exact = exact_solution(x_exact)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(x_euler, y_euler, 'r--', label='Euler Method')
plt.plot(x_rk4, y_rk4, 'bo-', label='RK4 Method')
plt.plot(x_exact, y_exact, 'g', label='Exact Solution')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Comparison of Euler and RK4 Methods')
plt.legend()
plt.grid(True)
plt.show()
