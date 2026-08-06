import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Generate sample data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Use a 1-D target vector to keep scikit-learn outputs scalar-friendly
y = y.ravel()

# Fit linear regression
model = LinearRegression()
model.fit(X, y)

# Predict values for plotting the line
X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_line = model.predict(X_line)

# Plot data points and regression line
plt.scatter(X, y, color="blue", label="Data points")
plt.plot(X_line, y_line, color="red", linewidth=2, label="Regression line")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.title("Linear Regression Example")
plt.show()

# Print the approximated line equation (safe scalar access)
slope = float(model.coef_[0])
intercept = float(model.intercept_)
# Print approximated (actual) line equation
print(f"Approximated line equation: y = {intercept:.2f} + {slope:.2f}x")

# Known true parameters used to generate the synthetic data
slope_true = 3.0
intercept_true = 4.0
print(f"Expected line equation (used to generate data): y = {intercept_true:.2f} + {slope_true:.2f}x")

# Print differences between estimated and true parameters
print(
	f"Difference: intercept = {intercept - intercept_true:.4f}, slope = {slope - slope_true:.4f}"
)

# Print the MSE and R2 score
y_pred = model.predict(X)
print("MSE:", mean_squared_error(y, y_pred))
print("R2:", r2_score(y, y_pred))
