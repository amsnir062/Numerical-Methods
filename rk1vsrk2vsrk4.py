import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    return (x**2 + y**2) / 10

# Problem setup
x0 = 0
y0 = 1
x_end = 0.4
h = 0.1

x_points = np.arange(x0, x_end + h, h)

# Containers
y_euler = [y0]
y_rk2 = [y0]
y_rk4 = [y0]

# Euler (RK1)
y = y0
for i in range(len(x_points)-1):
    y = y + h * f(x_points[i], y)
    y_euler.append(y)

# RK2 (Heun's method)
y = y0
for i in range(len(x_points)-1):
    k1 = h * f(x_points[i], y)
    k2 = h * f(x_points[i] + h, y + k1)
    y = y + (k1 + k2)/2
    y_rk2.append(y)

# RK4
y = y0
for i in range(len(x_points)-1):
    k1 = h * f(x_points[i], y)
    k2 = h * f(x_points[i] + h/2, y + k1/2)
    k3 = h * f(x_points[i] + h/2, y + k2/2)
    k4 = h * f(x_points[i] + h, y + k3)
    y = y + (k1 + 2*k2 + 2*k3 + k4)/6
    y_rk4.append(y)

# Reference "exact" solution using RK4 with tiny h
h_ref = 0.001
x_ref = np.arange(x0, x_end + h_ref, h_ref)
y_ref = [y0]
y = y0
for i in range(len(x_ref)-1):
    k1 = h_ref * f(x_ref[i], y)
    k2 = h_ref * f(x_ref[i] + h_ref/2, y + k1/2)
    k3 = h_ref * f(x_ref[i] + h_ref/2, y + k2/2)
    k4 = h_ref * f(x_ref[i] + h_ref, y + k3)
    y = y + (k1 + 2*k2 + 2*k3 + k4)/6
    y_ref.append(y)

# Plot
plt.figure(figsize=(10,6))
plt.plot(x_points, y_euler, 'o-', label='Euler (RK1)')
plt.plot(x_points, y_rk2, 's-', label='RK2')
plt.plot(x_points, y_rk4, '^-', label='RK4')
plt.plot(x_ref, y_ref, 'k-', linewidth=2, label='Reference (RK4 h=0.001)')

plt.xlabel('x')
plt.ylabel('y')
plt.title('Comparison of RK Methods')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
