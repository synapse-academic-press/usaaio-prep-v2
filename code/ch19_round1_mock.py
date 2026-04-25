"""Full-Length Round 1 Mock Exam

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch19-round1-mock.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.5 Problem 4 (20 points) — Calculus and Vectorized Gradient
# ======================================================================

import numpy as np


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.6 Problem 5 (80 points) — From-Scratch PCA Pipeline
# ======================================================================

import numpy as np
import matplotlib.pyplot as plt
np.random.seed(42)

# Generate correlated 2D data
mean = [3, 7]
cov = [[4, 3], [3, 9]]
X = np.random.multivariate_normal(mean, cov, size=200)


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.8 Problem 7 (40 points) — PyTorch Module Construction
# ======================================================================

import torch
import torch.nn as nn


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.8 Problem 7 (40 points) — PyTorch Module Construction
# ======================================================================

torch.manual_seed(0)
X = torch.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).float()


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.9 Problem 8 (25 points) — Transfer Learning with ResNet
# ======================================================================

import torch
import torch.nn as nn
from torchvision.models import resnet18
model = resnet18(weights='IMAGENET1K_V1')


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.10 Problem 9 (60 points) — Open-Ended Classification Pipeline
# ======================================================================

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

data = load_digits()
X = pd.DataFrame(data.data)
y = pd.Series(data.target)


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.10 Problem 9 (60 points) — Open-Ended Classification Pipeline
# ======================================================================

def my_prediction(X_test):
    ###INSERT YOUR CODE HERE###
    return y_pred


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 4 Solutions
# ======================================================================

import numpy as np

def logistic_gradient(X, y, theta):
    """
    Compute gradient of binary cross-entropy loss.

    X: (N, d), y: (N,), theta: (d,)
    Returns: gradient array of shape (d,)

    Mathematical form:
        grad = (1/N) * X^T (sigma(X theta) - y)

    Constraints obeyed:
        - No np.linalg (no @, no .T)
        - No loops
        - np.transpose() used for transpose
        - np.einsum used for matrix-vector products
    """
    N = X.shape[0]
    # z = X theta using einsum: contract axis 1 of X with axis 0 of theta
    z = np.einsum('nd,d->n', X, theta)            # shape (N,)
    sigma_z = 1.0 / (1.0 + np.exp(-z))            # shape (N,)
    residual = sigma_z - y                        # shape (N,)
    # grad = (1/N) * X^T residual
    # Transpose via np.transpose, contraction via einsum
    X_T = np.transpose(X)                         # shape (d, N)
    grad = (1.0 / N) * np.einsum('dn,n->d', X_T, residual)
    return grad

# Test
np.random.seed(0)
N, d = 100, 3
X_test = np.random.randn(N, d)
y_test = (np.random.rand(N) > 0.5).astype(float)
theta_test = np.zeros(d)
g = logistic_gradient(X_test, y_test, theta_test)
print("Gradient shape:", g.shape)
print("Gradient:", g)
# Expected output (approximate):
# Gradient shape: (3,)
# Gradient: [ 0.0281  0.0468 -0.0049]


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

mean_vec = np.mean(X, axis=0)
print("Column means:", mean_vec)
# Approximate output: Column means: [3.07  6.99]


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

X_centered = X - mean_vec


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

N = X_centered.shape[0]
# C = (1/N) * X_centered^T @ X_centered, using np.dot
C = (1.0 / N) * np.dot(np.transpose(X_centered), X_centered)
print("Covariance matrix:")
print(C)
# Approximate output:
# [[3.58  2.64]
#  [2.64  8.33]]


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

eigenvalues, eigenvectors = np.linalg.eigh(C)
# eigh returns eigenvalues in ascending order; reverse for descending
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
print("Eigenvalues:", eigenvalues)
print("Eigenvectors (columns):")
print(eigenvectors)
# Approximate output:
# Eigenvalues: [9.50  2.40]
# Eigenvectors depend on the random seed; columns are unit vectors


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

# First principal component (top eigenvector)
pc1 = eigenvectors[:, 0]

# Project X_centered onto pc1: scalar projection for each point
projections = np.dot(X_centered, pc1)  # shape (200,)

# Projected points in 2D (along pc1 direction)
X_proj = np.outer(projections, pc1)  # shape (200, 2)

plt.figure(figsize=(8, 6))
# Plot centered data
plt.scatter(X_centered[:, 0], X_centered[:, 1],
            alpha=0.4, label='Centered data', color='gray')
# Plot projected points on the PC1 line
plt.scatter(X_proj[:, 0], X_proj[:, 1],
            alpha=0.4, label='Projected onto PC1', color='black',
            marker='x')
# Draw the principal component direction as an arrow
scale = 3 * np.sqrt(eigenvalues[0])
plt.quiver(0, 0, pc1[0] * scale, pc1[1] * scale,
           angles='xy', scale_units='xy', scale=1,
           color='black', width=0.02, label='PC1 direction')
plt.axhline(0, color='gray', linewidth=0.5)
plt.axvline(0, color='gray', linewidth=0.5)
plt.axis('equal')
plt.legend()
plt.title('PCA: Data and First Principal Component')
plt.xlabel('Feature 1 (centered)')
plt.ylabel('Feature 2 (centered)')
plt.tight_layout()
plt.show()


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

# Reconstruct from 1-component PCA
X_reconstructed = np.outer(projections, pc1)  # shape (200, 2)

# Mean squared reconstruction error
mse = np.mean(np.sum((X_centered - X_reconstructed) ** 2, axis=1))
print("Mean squared reconstruction error:", mse)
# Approximate output: ~2.40 (close to lambda_2)


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 5 Solutions
# ======================================================================

U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

# Right singular vectors (rows of Vt) should match eigenvectors of C
print("Right singular vectors (Vt):")
print(Vt)
print("\nEigenvectors of C (transposed for comparison):")
print(np.transpose(eigenvectors))

# Singular values should satisfy: sigma_i = sqrt(lambda_i * N)
expected_sigmas = np.sqrt(eigenvalues * N)
print("\nSingular values from SVD:", S)
print("sqrt(lambda * N):   ", expected_sigmas)
# These two arrays should match (up to sign flips in vectors)

# Approximate output:
# Singular values from SVD: [43.59 21.92]
# sqrt(lambda * N):         [43.59 21.92]
# Match (up to sign flips in eigenvectors): True


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 7 Solutions
# ======================================================================

import torch
import torch.nn as nn

class MySigmoid(nn.Module):
    """Sigmoid activation: sigma(x) = 1 / (1 + exp(-x))."""

    def forward(self, x):
        return 1.0 / (1.0 + torch.exp(-x))


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 7 Solutions
# ======================================================================

class MyLogisticRegression(nn.Module):
    """Logistic regression: linear layer + sigmoid, outputting (B,)."""

    def __init__(self, input_dim):
        super().__init__()
        # Single output neuron for binary classification
        self.linear = nn.Linear(input_dim, 1)
        self.sigmoid = MySigmoid()

    def forward(self, x):
        # x shape: (B, d)
        out = self.linear(x)        # shape: (B, 1)
        out = self.sigmoid(out)      # shape: (B, 1)
        return out.squeeze(-1)       # shape: (B,)


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 7 Solutions
# ======================================================================

torch.manual_seed(0)
X = torch.randn(200, 2)
y = (X[:, 0] + X[:, 1] > 0).float()

# Initialize model, loss, optimizer
model = MyLogisticRegression(input_dim=2)
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

# Training loop
for epoch in range(200):
    # Forward pass
    y_pred = model(X)
    loss = criterion(y_pred, y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Expected output (approximate):
# Epoch 50, Loss: 0.30xx
# Epoch 100, Loss: 0.21xx
# Epoch 150, Loss: 0.17xx
# Epoch 200, Loss: 0.15xx

# Plot decision boundary
import matplotlib.pyplot as plt
import numpy as np

# Create a grid
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                      np.linspace(y_min, y_max, 200))
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)

with torch.no_grad():
    Z = model(grid).numpy().reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, levels=[0, 0.5, 1], alpha=0.3,
             colors=['white', 'gray'])
plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
# Plot training points
plt.scatter(X[y == 0, 0], X[y == 0, 1], c='white',
            edgecolors='black', label='Class 0')
plt.scatter(X[y == 1, 0], X[y == 1, 1], c='gray',
            edgecolors='black', label='Class 1')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Logistic Regression Decision Boundary')
plt.legend()
plt.tight_layout()
plt.show()


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 7 Solutions
# ======================================================================

import torch
import torch.nn as nn

class My_Threshold(nn.Module):
    """Heaviside step: 1 if x >= 0, else 0. Element-wise, no parameters."""
    def forward(self, x):
        return (x >= 0).float()

class My_Linear(nn.Module):
    """Linear layer Wx + b built from explicit nn.Parameter tensors."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(out_features, in_features))
        self.b = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # x: (B, in_features); output: (B, out_features)
        return x @ torch.transpose(self.W, 0, 1) + self.b

class My_Triangle(nn.Module):
    """Hand-weighted point-in-triangle classifier. Inference only."""
    def __init__(self):
        super().__init__()
        self.lin1 = My_Linear(2, 3)   # 3 edge tests
        self.thr1 = My_Threshold()
        self.lin2 = My_Linear(3, 1)   # logical AND
        self.thr2 = My_Threshold()

        # Manually set weights for triangle with vertices
        # A = (0, 0), B = (3, 1), C = (1, 5)
        with torch.no_grad():
            self.lin1.W.copy_(torch.tensor([
                [-1.0,  3.0],   # edge AB inward half-plane
                [-4.0, -2.0],   # edge BC inward half-plane
                [ 5.0, -1.0],   # edge CA inward half-plane
            ]))
            self.lin1.b.copy_(torch.tensor([0.0, 14.0, 0.0]))
            self.lin2.W.copy_(torch.tensor([[1.0, 1.0, 1.0]]))
            self.lin2.b.copy_(torch.tensor([-2.5]))   # sum >= 3 passes

        # Inference-only: freeze every parameter
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        h = self.thr1(self.lin1(x))   # (B, 3), half-plane indicators
        y = self.thr2(self.lin2(h))   # (B, 1), AND of the three
        return y.squeeze(-1)          # (B,)

# Test
model = My_Triangle()
pts = torch.tensor([[1.0, 1.0],    # inside
                    [2.0, 3.0],    # on edge BC (boundary, counted as inside)
                    [0.0, 3.0],    # outside
                    [4.0, 0.0]])   # outside
print(model(pts))
# Expected output: tensor([1., 1., 0., 0.])

# Verify freezing
for name, p in model.named_parameters():
    assert p.requires_grad is False, f"{name} still trainable"
print("All parameters frozen.")


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 8 Solutions
# ======================================================================

import numpy as np

total_params = 0
for p in model.parameters():
    # p.shape is a torch.Size; np.prod returns the total element count
    total_params += int(np.prod(p.shape))
print(f"Total learnable parameters: {total_params:,}")
# Output: Total learnable parameters: 11,689,512


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 8 Solutions
# ======================================================================

model.fc = nn.Linear(512, 5)
print(model.fc)
# Output: Linear(in_features=512, out_features=5, bias=True)


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 8 Solutions
# ======================================================================

# Freeze all parameters
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the new fc layer
for param in model.fc.parameters():
    param.requires_grad = True

# Verify: print each parameter name and requires_grad
for name, param in model.named_parameters():
    print(f"{name}: requires_grad={param.requires_grad}")
# Only fc.weight and fc.bias should show requires_grad=True
# All other lines should show requires_grad=False


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 9 Solutions
# ======================================================================

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

data = load_digits()
X = pd.DataFrame(data.data)
y = pd.Series(data.target)

print("X shape:", X.shape)          # (1797, 64)
print("y shape:", y.shape)          # (1797,)
print("\nClass distribution:")
print(y.value_counts().sort_index())
# Each digit class has approximately 178-182 samples

print("\nFeature statistics:")
print(f"Min value: {X.values.min()}")    # 0.0
print(f"Max value: {X.values.max()}")    # 16.0
print(f"Mean value: {X.values.mean():.2f}")  # ~5.62


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 9 Solutions
# ======================================================================

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

# 5-fold stratified CV, scoring macro-F1
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grader's baseline: default KNeighborsClassifier on raw features
baseline = KNeighborsClassifier()
baseline_scores = cross_val_score(baseline, X, y, cv=cv, scoring='f1_macro')
print(f"Baseline Macro-F1: {baseline_scores.mean():.4f} "
      f"+/- {baseline_scores.std():.4f}")

# Candidate pipeline: scale + kNN
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=5, weights='distance')),
])
scores = cross_val_score(pipe, X, y, cv=cv, scoring='f1_macro')
print(f"Pipeline Macro-F1: {scores.mean():.4f} "
      f"+/- {scores.std():.4f}")
# Approximate output:
# Baseline Macro-F1: ~0.985
# Pipeline Macro-F1: ~0.987


# ======================================================================
# Chapter 19: Full-Length Round 1 Mock Exam — Nine Problems, 300 Points, Three Hours > 19.11 Solutions > Problem 9 Solutions
# ======================================================================

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

configs = [
    ("raw + kNN(k=5, uniform)",
     Pipeline([('knn', KNeighborsClassifier(n_neighbors=5))])),
    ("StandardScaler + kNN(k=5, distance)",
     Pipeline([('scaler', StandardScaler()),
               ('knn', KNeighborsClassifier(n_neighbors=5,
                                            weights='distance'))])),
    ("MinMaxScaler + kNN(k=3, distance)",
     Pipeline([('scaler', MinMaxScaler()),
               ('knn', KNeighborsClassifier(n_neighbors=3,
                                            weights='distance'))])),
    ("PCA(30) + StandardScaler + kNN(k=5, distance)",
     Pipeline([('pca', PCA(n_components=30, random_state=42)),
               ('scaler', StandardScaler()),
               ('knn', KNeighborsClassifier(n_neighbors=5,
                                            weights='distance'))])),
    ("StandardScaler + kNN(k=7, distance, cosine)",
     Pipeline([('scaler', StandardScaler()),
               ('knn', KNeighborsClassifier(n_neighbors=7,
                                            weights='distance',
                                            metric='cosine'))])),
]

print(f"{'Configuration':<48} {'Mean F1':>8} {'Std':>8}")
print("-" * 66)
best_score = 0
best_pipe = None
for name, cfg in configs:
    s = cross_val_score(cfg, X, y, cv=cv, scoring='f1_macro')
    mean_f1 = s.mean()
    print(f"{name:<48} {mean_f1:>8.4f} {s.std():>8.4f}")
    if mean_f1 > best_score:
        best_score = mean_f1
        best_pipe = cfg

# Approximate output (seed-dependent):
# raw + kNN(k=5, uniform)                           ~0.985  ~0.006
# StandardScaler + kNN(k=5, distance)               ~0.987  ~0.005
# MinMaxScaler + kNN(k=3, distance)                 ~0.988  ~0.006
# PCA(30) + StandardScaler + kNN(k=5, distance)     ~0.986  ~0.006
# StandardScaler + kNN(k=7, distance, cosine)       ~0.984  ~0.006

# Fit the best pipeline on all training data
best_pipe.fit(X, y)

def my_prediction(X_test):
    """Predict digit classes using the trained kNN pipeline.

    Signature matches the 2026 USAAIO R1 P9 grader contract:
    X_test is a pandas DataFrame; returns a pandas Series.
    """
    return pd.Series(best_pipe.predict(X_test))

