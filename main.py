import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("C:/Users/tanya/Downloads/weight-height.csv")

x = data["Height"].values
y = data["Weight"].values

n = len(x)

X = np.column_stack((np.ones(n), x))
y_vec = y

x0 = np.zeros(2)


#1
def calculate_objective(X, y, w):
    return (1/(2*n)) * np.linalg.norm(X @ w - y)**2

def compute_gradient(X, y, w):
    return (1/n) * X.T @ (X @ w - y)

def gradient_descent(X, y, w0, gamma, iterations=1000):
    w = w0.copy()
    for i in range(iterations):
        grad = compute_gradient(X, y, w)
        w = w - gamma * grad
    return w

beta = (1/n) * (np.linalg.norm(X, 2)**2)
gamma = 1 / beta

print("beta =", beta)
print("gamma =", gamma)

w_mse = gradient_descent(X, y_vec, x0, gamma)


#2
def stochastic_gradient_descent(X, y, w0, gamma, epochs=10):
    w = w0.copy()
    n = len(y)

    for i in range(epochs):
        for i in np.random.permutation(n):
            xi = X[i]
            yi = y[i]
            grad = (xi @ w - yi) * xi
            w = w - gamma * grad

    return w

w_sgd = stochastic_gradient_descent(X, y_vec, x0, gamma)

#3
def calculate_mae(X, y, w):
    return np.mean(np.abs(X @ w - y))

def compute_subgradient(X, y, w):
    return (1/n) * X.T @ np.sign(X @ w - y)

def subgradient_descent(X, y, w0, gamma, iterations=1000):
    w = w0.copy()
    for i in range(iterations):
        grad = compute_subgradient(X, y, w)
        w = w - gamma * grad
    return w

w_mae = subgradient_descent(X, y_vec, x0, gamma)

#4
def stochastic_subgradient_descent(X, y, w0, gamma, epochs=10):
    w = w0.copy()
    n = len(y)

    for i in range(epochs):
        for i in np.random.permutation(n):
            xi = X[i]
            yi = y[i]
            grad = np.sign(xi @ w - yi) * xi
            w = w - gamma * grad
    return w

w_smae = stochastic_subgradient_descent(X, y_vec, x0, gamma)

plt.figure(figsize=(8,6))

plt.scatter(x, y, alpha=0.3)

x_line = np.linspace(min(x), max(x), 100)

plt.plot(x_line, w_mse[0] + w_mse[1]*x_line, label="MSE (GD)")
plt.plot(x_line, w_sgd[0] + w_sgd[1]*x_line, label="MSE (SGD)")
plt.plot(x_line, w_mae[0] + w_mae[1]*x_line, label="MAE")
plt.plot(x_line, w_smae[0] + w_smae[1]*x_line, label="MAE (SGD)")

plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("Regression comparison")
plt.legend()
plt.show()