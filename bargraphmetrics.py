import matplotlib.pyplot as plt
import numpy as np

# Models
models = ['Linear Regression', 'Decision Tree', 'Random Forest']

# Metrics
MAE = [29582.495, 3655.851, 3474.493]
MSE = [1776116987.434, 147855596.604, 90181642.980]
RMSE = [42144.003, 12159.589, 9496.402]
R2 = [0.755, 0.980, 0.988]

# Set width of bar
barWidth = 0.2
r1 = np.arange(len(models))
r2 = [x + barWidth for x in r1]
r3 = [x + barWidth for x in r2]
r4 = [x + barWidth for x in r3]

# Make the plot
plt.figure(figsize=(12,6))
plt.bar(r1, MAE, width=barWidth, label='MAE')
plt.bar(r2, MSE, width=barWidth, label='MSE')
plt.bar(r3, RMSE, width=barWidth, label='RMSE')
plt.bar(r4, R2, width=barWidth, label='R2 Score')

# Add labels
plt.xlabel('Models', fontweight='bold')
plt.ylabel('Values', fontweight='bold')
plt.title('Comparison of Model Metrics')
plt.xticks([r + 1.5*barWidth for r in range(len(models))], models)
plt.legend()
plt.yscale('log')  # This makes all values visible

plt.show()