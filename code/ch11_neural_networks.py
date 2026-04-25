"""Neural Networks: Backpropagation, BatchNorm, Initialization

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch11-neural-networks.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 11: Neural Network Foundations > 11.3 Forward Propagation > General Forward Pass Equations > BUILD IT: Forward Pass from Scratch
# ======================================================================

import numpy as np

def forward_pass(X: np.ndarray, weights: list, biases: list,
                 activation: str = "relu") -> tuple:
    """
    Forward pass through an MLP with ReLU hidden layers.
    Returns all intermediate values needed for backpropagation.

    Args:
        X: Input data, shape (n_samples, n_features)
        weights: List of weight matrices [W1, W2, ..., WL]
        biases: List of bias vectors [b1, b2, ..., bL]
        activation: Activation function for hidden layers

    Returns:
        Tuple of (activations, pre_activations) for all layers
    """
    activations = [X]      # a[0] = input
    pre_activations = []   # z values before activation

    for i, (W, b) in enumerate(zip(weights, biases)):
        # Linear transformation: z = Wa + b
        z = activations[-1] @ W.T + b
        pre_activations.append(z)

        # Apply activation (ReLU for hidden, none for output)
        if i < len(weights) - 1:  # hidden layer
            if activation == "relu":
                a = np.maximum(0, z)
            elif activation == "sigmoid":
                a = 1.0 / (1.0 + np.exp(-z))
            else:
                a = z  # linear
        else:
            a = z  # output layer: raw logits

        activations.append(a)

    return activations, pre_activations

# Test with the example from SEE IT
rng = np.random.default_rng(42)
W1 = np.array([[0.5, -0.3], [0.8, 0.1]])
b1 = np.array([0.1, -0.2])
W2 = np.array([[0.2, 0.7]])
b2 = np.array([0.0])

X = np.array([[1.0, 0.0]])  # single sample, 2 features
activations, pre_acts = forward_pass(X, [W1, W2], [b1, b2])

print(f"Input:  {activations[0]}")
print(f"Hidden: {activations[1]}")
print(f"Output: {activations[2]}")
# Output:
# Input:  [[1. 0.]]
# Hidden: [[0.6 0.6]]
# Output: [[0.54]]


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.4 Backpropagation > SEE IT: Gradient Flow in Backpropagation > BUILD IT: Backpropagation from Scratch
# ======================================================================

import numpy as np

class NeuralNetFromScratch:
    """
    2-layer MLP with ReLU activation, trained via backpropagation.
    No PyTorch — pure NumPy. This is what USAAIO tests.
    """

    def __init__(self, input_dim: int, hidden_dim: int,
                 output_dim: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        # He initialization for ReLU networks
        scale1 = np.sqrt(2.0 / input_dim)   # He init
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.W1 = rng.standard_normal((hidden_dim, input_dim)) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.standard_normal((output_dim, hidden_dim)) * scale2
        self.b2 = np.zeros(output_dim)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass. Stores intermediates for backprop."""
        # X shape: (batch_size, input_dim)
        self.X = X
        self.z1 = X @ self.W1.T + self.b1          # (batch, hidden)
        self.a1 = np.maximum(0, self.z1)             # ReLU
        self.z2 = self.a1 @ self.W2.T + self.b2     # (batch, output)
        return self.z2

    def backward(self, y_true: np.ndarray, learning_rate: float = 0.01):
        """Backward pass + parameter update. MSE loss."""
        batch_size = y_true.shape[0]

        # Output error: δ² = (1/n)(ŷ - y)
        delta2 = (self.z2 - y_true) / batch_size      # (batch, output)

        # Gradients for layer 2
        dW2 = delta2.T @ self.a1                       # (output, hidden)
        db2 = delta2.sum(axis=0)                       # (output,)

        # Propagate through layer 2 weights
        da1 = delta2 @ self.W2                         # (batch, hidden)

        # Propagate through ReLU
        delta1 = da1 * (self.z1 > 0).astype(float)    # (batch, hidden)

        # Gradients for layer 1
        dW1 = delta1.T @ self.X                        # (hidden, input)
        db1 = delta1.sum(axis=0)                       # (hidden,)

        # Update parameters (gradient descent)
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

    def mse_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """MSE: (1/2n) Σ(ŷ-y)² — the 1/2 cancels the 2 in the derivative."""
        return 0.5 * ((y_pred - y_true) ** 2).mean()

# --- Train on a simple regression task ---
rng = np.random.default_rng(42)
X_train = rng.standard_normal((200, 2))
y_train = (3 * X_train[:, 0] - 2 * X_train[:, 1] + 1).reshape(-1, 1)

net = NeuralNetFromScratch(input_dim=2, hidden_dim=32, output_dim=1)

for epoch in range(500):
    y_pred = net.forward(X_train)
    loss = net.mse_loss(y_pred, y_train)
    net.backward(y_train, learning_rate=0.01)
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch+1}: Loss = {loss:.4f}")

# Output (approximate — loss should decrease steadily):
# Epoch 100: Loss = ~0.5-2.0
# Epoch 200: Loss = ~0.1-0.5
# Epoch 300: Loss = ~0.01-0.1
# Epoch 400: Loss = ~0.005-0.05
# Epoch 500: Loss = ~0.001-0.01


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.5 Batch Normalization > Training vs. Inference
# ======================================================================

import torch
import torch.nn as nn

# In a model
bn = nn.BatchNorm1d(128)  # normalizes 128 features

# During training — uses batch statistics
bn.train()
x = torch.randn(32, 128)  # batch of 32
out = bn(x)  # normalized using this batch's mean/var

# During inference — uses running statistics
bn.eval()
x_test = torch.randn(1, 128)
out_test = bn(x_test)  # normalized using stored running mean/var


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.6 Dropout > SEE IT: Dropout as Random Neuron Deactivation
# ======================================================================

import torch.nn as nn

# Add dropout to a model
class RegularizedNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)  # drop 30% of neurons
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)  # only active during model.train()
        return self.fc2(x)


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.6 Dropout > Layer Normalization
# ======================================================================

import torch.nn as nn

# LayerNorm normalizes over the feature dimension
ln = nn.LayerNorm(128)  # for features of size 128

# Works the same regardless of batch size — even batch_size=1
x = torch.randn(1, 128)
out = ln(x)  # normalized across 128 features for this one sample


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.7 Weight Initialization > He Initialization > SEE IT: Effect of Initialization on Gradient Flow
# ======================================================================

import torch
import torch.nn as nn

# Manual He initialization
layer = nn.Linear(784, 256)
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
nn.init.zeros_(layer.bias)


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.8 Putting It All Together in PyTorch > BUILD IT: Production-Quality MLP in PyTorch
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    """MLP with BatchNorm and Dropout for MNIST classification."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

# Data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_data = torchvision.datasets.MNIST('./data', train=True,
                                         download=True, transform=transform)
test_data = torchvision.datasets.MNIST('./data', train=False,
                                        download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

# Model, loss, optimizer
model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train
for epoch in range(10):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
    print(f"Epoch {epoch+1}/10 — Loss: {total_loss/total:.4f}, "
          f"Acc: {correct/total:.4f}")

# Evaluate
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {correct/total:.4f}")
# Output (approximate): Test Accuracy: ~0.98


# ======================================================================
# Chapter 11: Neural Network Foundations > 11.10 Practice Problems > EXERCISE: Backpropagation by Hand (20 minutes) > EXERCISE: Debugging a Broken Network (20 minutes)
# ======================================================================

import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256),
    nn.Linear(256, 10)
)

optimizer = torch.optim.SGD(model.parameters(), lr=10.0)
criterion = nn.MSELoss()

for epoch in range(5):
    for images, labels in train_loader:
        output = model(images)
        loss = criterion(output, labels.float())
        loss.backward()
        optimizer.step()

