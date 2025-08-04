import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    """The derivative function dy/dx."""
    return (x**2 + y**2) / 10

# Initial conditions
x0 = 0
y0 = 1
h = 0.2
x_end = 0.4

# Prepare arrays to store results
x_values = [x0]
y_values = [y0]

# Number of steps
n_steps = int((x_end - x0) / h)

# RK4 iteration
x = x0
y = y0
for i in range(n_steps):
    k1 = h * f(x, y)
    k2 = h * f(x + h/2, y + k1/2)
    k3 = h * f(x + h/2, y + k2/2)
    k4 = h * f(x + h, y + k3)
    
    y = y + (k1 + 2*k2 + 2*k3 + k4)/6
    x = x + h
    
    x_values.append(x)
    y_values.append(y)

# Print the results
print("x\t\ty")
for xi, yi in zip(x_values, y_values):
    print(f"{xi:.1f}\t\t{yi:.6f}")

plt.plot(x_values, y_values, marker='o')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Solution of dy/dx = (x^2 + y^2)/10 using RK4')
plt.grid(True)
plt.show()
