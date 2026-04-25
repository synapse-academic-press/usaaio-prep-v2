"""PyTorch Fundamentals

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch10-pytorch.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > Creating Tensors
# ======================================================================

import torch

# From Python lists
a = torch.tensor([1.0, 2.0, 3.0])
print(a)          # tensor([1., 2., 3.])
print(a.shape)    # torch.Size([3])
print(a.dtype)    # torch.float32

# Common creation functions (match NumPy patterns)
zeros = torch.zeros(2, 3)        # 2x3 matrix of zeros
ones = torch.ones(4)             # vector of ones
eye = torch.eye(3)               # 3x3 identity matrix
rand = torch.rand(2, 3)          # uniform random in [0, 1)
randn = torch.randn(2, 3)       # standard normal

# Specify dtype explicitly for competition clarity
X = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > Tensor Operations
# ======================================================================

import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

# Element-wise operations
print(a + b)      # tensor([5., 7., 9.])
print(a * b)      # tensor([4., 10., 18.])

# Dot product
print(a @ b)      # tensor(32.)

# Matrix multiplication
A = torch.randn(3, 4)
B = torch.randn(4, 2)
C = A @ B         # shape: (3, 2)

# Reshaping
x = torch.arange(12)
print(x.view(3, 4))     # reshape to 3x4
print(x.view(3, -1))    # -1 infers the dimension

# Indexing (same as NumPy)
M = torch.arange(12).view(3, 4).float()
print(M[0, :])    # first row
print(M[:, 1])    # second column
print(M[1:, :2])  # rows 1-2, columns 0-1


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > Broadcasting
# ======================================================================

import torch

# Scalar broadcast: adds 5 to every element
A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(A + 5)
# tensor([[6., 7.],
#         [8., 9.]])

# Vector broadcast: adds [10, 20] to each row
row = torch.tensor([10.0, 20.0])
print(A + row)
# tensor([[11., 22.],
#         [13., 24.]])

# Column broadcast: adds [[100], [200]] to each column
col = torch.tensor([[100.0], [200.0]])
print(A + col)
# tensor([[101., 102.],
#         [203., 204.]])


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > Tensor Data Types
# ======================================================================

import torch

# Integer tensor — will cause errors with nn.Linear
x_int = torch.tensor([1, 2, 3])
print(x_int.dtype)  # torch.int64

# Fix: cast to float
x_float = x_int.float()
print(x_float.dtype)  # torch.float32


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > NumPy ↔ PyTorch Conversion
# ======================================================================

import torch
import numpy as np

# NumPy → PyTorch
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)       # shares memory — changes to one affect the other

# PyTorch → NumPy
t2 = torch.tensor([4.0, 5.0])
arr2 = t2.numpy()               # shares memory (CPU tensors only)

# Safe copy (no shared memory)
arr3 = t2.detach().cpu().numpy()


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > In-Place Operations
# ======================================================================

import torch

x = torch.tensor([1.0, 2.0, 3.0])
x.add_(5)     # in-place: x is now [6, 7, 8]
x.mul_(2)     # in-place: x is now [12, 14, 16]
x.zero_()     # in-place: x is now [0, 0, 0]
x.fill_(3.0)  # in-place: x is now [3, 3, 3]


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > Boolean Masks and Fancy Indexing
# ======================================================================

import torch

x = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0])

# Boolean mask
mask = x > 0
print(mask)          # tensor([True, False, True, False, True])
print(x[mask])       # tensor([1., 3., 5.])

# Replace negatives with zero (manual ReLU)
x_relu = torch.where(x > 0, x, torch.zeros_like(x))
print(x_relu)        # tensor([1., 0., 3., 0., 5.])

# Count elements meeting a condition
print((x > 0).sum().item())  # 3


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.2 Tensors: The Foundation > GPU Tensors
# ======================================================================

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create tensor directly on GPU
x = torch.randn(1000, 1000, device=device)

# Move existing tensor to GPU
y = torch.randn(1000, 1000)
y = y.to(device)

# Operations require tensors on the same device
z = x @ y  # works — both on same device


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.3 Autograd — Automatic Differentiation > How Autograd Works
# ======================================================================

import torch

# Create tensors with gradient tracking
x = torch.tensor(3.0, requires_grad=True)
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# Forward pass — PyTorch builds the graph as this runs
y = w * x + b  # y = 2*3 + 1 = 7

# Backward pass — compute all gradients
y.backward()

# Access gradients
print(f"dy/dx = {x.grad}")  # 2.0 (equals w)
print(f"dy/dw = {w.grad}")  # 3.0 (equals x)
print(f"dy/db = {b.grad}")  # 1.0


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.3 Autograd — Automatic Differentiation > How Autograd Works > PROVE IT: Verifying Autograd with the Chain Rule
# ======================================================================

import torch

x = torch.tensor(2.0, requires_grad=True)
u = x ** 2 + 3 * x
f = u ** 2
f.backward()
print(f"df/dx = {x.grad.item()}")  # 140.0 — matches hand computation


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.3 Autograd — Automatic Differentiation > Gradient Computation for a Loss Function
# ======================================================================

import torch

torch.manual_seed(42)

# Synthetic data: y = 3x + 2 + noise
X = torch.randn(100, 1)
y_true = 3 * X + 2 + 0.1 * torch.randn(100, 1)

# Parameters (requires_grad=True tells PyTorch to track these)
w = torch.randn(1, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

# Forward pass
y_pred = X @ w + b
loss = ((y_pred - y_true) ** 2).mean()

# Backward pass
loss.backward()

print(f"Loss: {loss.item():.4f}")
print(f"dL/dw: {w.grad.item():.4f}")
print(f"dL/db: {b.grad.item():.4f}")
# Output (approximate — depends on random seed):
# Loss: ~5-15
# dL/dw: negative (gradient points toward w=3)
# dL/db: negative (gradient points toward b=2)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.3 Autograd — Automatic Differentiation > Gradient Accumulation and Zeroing
# ======================================================================

import torch

x = torch.tensor(2.0, requires_grad=True)

# First backward
y1 = x ** 2  # dy1/dx = 2x = 4
y1.backward()
print(x.grad)  # tensor(4.)

# Second backward WITHOUT zeroing — gradients accumulate
y2 = x ** 3  # dy2/dx = 3x^2 = 12
y2.backward()
print(x.grad)  # tensor(16.) — NOT 12, but 4 + 12 = 16

# Fix: zero gradients before each backward pass
x.grad.zero_()
y3 = x ** 3
y3.backward()
print(x.grad)  # tensor(12.) — correct


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.3 Autograd — Automatic Differentiation > Detaching from the Graph
# ======================================================================

import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2

# .detach() creates a tensor with the same value but no gradient tracking
y_detached = y.detach()
print(y_detached.requires_grad)  # False

# .item() extracts a Python scalar from a single-element tensor
print(y.item())  # 9.0

# no_grad context manager — more efficient for inference
with torch.no_grad():
    z = x * 2  # no graph is built
    print(z.requires_grad)  # False


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.4 Building Models with nn.Module > Key Layers
# ======================================================================

import torch.nn as nn

# Linear (fully connected) layer: y = Wx + b
linear = nn.Linear(in_features=784, out_features=128)

# Activation functions
relu = nn.ReLU()
sigmoid = nn.Sigmoid()
softmax = nn.Softmax(dim=1)

# Dropout (regularization — randomly zeros elements during training)
dropout = nn.Dropout(p=0.5)

# Batch normalization (normalizes activations across a batch)
bn = nn.BatchNorm1d(num_features=128)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.4 Building Models with nn.Module > Building a Custom Model
# ======================================================================

import torch
import torch.nn as nn

class TwoLayerNet(nn.Module):
    """A simple two-layer classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, input_dim)
        x = self.layer1(x)    # → (batch_size, hidden_dim)
        x = self.relu(x)      # element-wise activation
        x = self.layer2(x)    # → (batch_size, output_dim)
        return x               # raw logits (no softmax here)

# Create model and inspect
model = TwoLayerNet(input_dim=784, hidden_dim=128, output_dim=10)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params}")
# 784*128 + 128 + 128*10 + 10 = 101,770


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.4 Building Models with nn.Module > Sequential: The Quick Alternative
# ======================================================================

import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 10)
)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.4 Building Models with nn.Module > Inspecting Parameters
# ======================================================================

import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

# List all parameters with names
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}, requires_grad={param.requires_grad}")
# Output:
# 0.weight: torch.Size([256, 784]), requires_grad=True
# 0.bias: torch.Size([256]), requires_grad=True
# 2.weight: torch.Size([10, 256]), requires_grad=True
# 2.bias: torch.Size([10]), requires_grad=True

# Total parameter count
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total: {total}, Trainable: {trainable}")
# Total: 203530, Trainable: 203530


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.4 Building Models with nn.Module > Moving Models to GPU
# ======================================================================

import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = nn.Linear(784, 10)
model = model.to(device)

# Now all parameters live on the GPU
for name, param in model.named_parameters():
    print(f"{name}: device={param.device}")


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.5 Loss Functions and Optimizers > Loss Functions
# ======================================================================

import torch
import torch.nn as nn

# Cross-entropy loss for classification
criterion = nn.CrossEntropyLoss()

# logits: raw model output (batch_size, num_classes)
logits = torch.randn(4, 3)   # 4 samples, 3 classes
targets = torch.tensor([0, 2, 1, 0])  # true class indices

loss = criterion(logits, targets)
print(f"Loss: {loss.item():.4f}")


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.5 Loss Functions and Optimizers > Optimizers
# ======================================================================

import torch.optim as optim

# Stochastic Gradient Descent
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam (adaptive learning rate — good default)
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.5 Loss Functions and Optimizers > Learning Rate Schedules
# ======================================================================

import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR

optimizer = optim.Adam(model.parameters(), lr=0.001)

# Reduce LR by 0.1x every 10 epochs
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

# Cosine annealing — smooth decay following a cosine curve
scheduler = CosineAnnealingLR(optimizer, T_max=50)

# In the training loop, after optimizer.step():
# scheduler.step()


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.6 The Training Loop > DataLoader: Batching Your Data
# ======================================================================

from torch.utils.data import DataLoader, TensorDataset
import torch

# Create a dataset from tensors
X_train = torch.randn(1000, 784)
y_train = torch.randint(0, 10, (1000,))
dataset = TensorDataset(X_train, y_train)

# DataLoader handles batching and shuffling
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Iterate over batches
for batch_X, batch_y in loader:
    print(f"Batch shape: {batch_X.shape}, Labels shape: {batch_y.shape}")
    break
# Output: Batch shape: torch.Size([32, 784]), Labels shape: torch.Size([32])


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.6 The Training Loop > Complete Training Pipeline
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

def train_model(model, train_loader, val_loader, epochs, lr, device):
    """Standard PyTorch training pipeline."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        # --- Training phase ---
        model.train()  # enable dropout, batch norm in training mode
        train_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()            # 1. Zero gradients
            output = model(X_batch)          # 2. Forward pass
            loss = criterion(output, y_batch)  # 3. Compute loss
            loss.backward()                  # 4. Backward pass
            optimizer.step()                 # 5. Update parameters

            train_loss += loss.item() * X_batch.size(0)
            _, predicted = output.max(1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        train_loss /= total
        train_acc = correct / total

        # --- Validation phase ---
        model.eval()   # disable dropout, batch norm uses running stats
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():  # no gradient computation during evaluation
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                _, predicted = output.max(1)
                val_correct += (predicted == y_batch).sum().item()
                val_total += y_batch.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        print(f"Epoch {epoch+1}/{epochs} — "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.3f} — "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.3f}")


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.7 Putting It Together: MNIST Classifier > BUILD IT: MNIST Classifier with PyTorch
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# --- Device setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

# --- Load MNIST ---
transform = transforms.Compose([
    transforms.ToTensor(),           # PIL image → tensor, scales to [0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
])

train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# --- Define model ---
class MNISTClassifier(nn.Module):
    """Two hidden layers with ReLU activation for digit classification."""

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()           # 28x28 → 784
        self.fc1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 10)         # 10 digit classes

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)  # raw logits

model = MNISTClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- Training loop ---
for epoch in range(5):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    avg_loss = running_loss / total
    print(f"Epoch {epoch+1}/5 — Loss: {avg_loss:.4f}, Accuracy: {train_acc:.4f}")

# --- Evaluation ---
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

test_acc = correct / total
print(f"\nTest Accuracy: {test_acc:.4f}")
# Output (approximate): Test Accuracy: ~0.97-0.98


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.8 Saving and Loading Models
# ======================================================================

import torch

# Save model weights (recommended approach)
torch.save(model.state_dict(), 'model_weights.pth')

# Load model weights
model2 = MNISTClassifier()
model2.load_state_dict(torch.load('model_weights.pth', weights_only=True))
model2.eval()  # set to evaluation mode


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.8 Saving and Loading Models > Inspecting the State Dict
# ======================================================================

import torch

# Inspect what's inside
for name, param in model.named_parameters():
    print(f"{name}: shape={param.shape}")
# Output:
# fc1.weight: shape=torch.Size([256, 784])
# fc1.bias: shape=torch.Size([256])
# fc2.weight: shape=torch.Size([128, 256])
# fc2.bias: shape=torch.Size([128])
# fc3.weight: shape=torch.Size([10, 128])
# fc3.bias: shape=torch.Size([10])


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.9 Debugging PyTorch Models
# ======================================================================

# Debugging technique: print shapes in forward()
def forward(self, x):
    print(f"Input: {x.shape}")
    x = self.flatten(x)
    print(f"After flatten: {x.shape}")
    x = self.relu1(self.fc1(x))
    print(f"After fc1: {x.shape}")
    # Remove print statements once shapes are verified
    return self.fc3(self.relu2(self.fc2(x)))


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min)
# ======================================================================

import torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.relu = nn.ReLU()

    def forward(self, x):
        # TODO — one line
        pass


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min) > 🔵 FIX IT: Wrong dtype for cross-entropy (5 min)
# ======================================================================

import torch
import torch.nn.functional as F

x = torch.randint(0, 10, (32,)).float()   # <-- bug
y = torch.randn(32, 10, requires_grad=True)
loss = F.cross_entropy(y, x)
loss.backward()


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min) > 🔵 FIX IT: Device placement mismatch (6 min)
# ======================================================================

device = "cuda"
model = MyModel().to(device)

for X, y in loader:
    X = X.to(device)
    logits = model(X)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min) > 🔵 FIX IT: Silent broadcasting mistake (8 min)
# ======================================================================

# Goal: batched mean-squared loss per sample
pred = torch.randn(32, 10)
target = torch.randn(32)                   # shape (32,)
loss_per_sample = ((pred - target) ** 2).mean(dim=1)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min) > 🔵 FIX IT: Wrong loss for multi-label classification (6 min)
# ======================================================================

# Multi-label: each sample has 0-3 labels out of 5 classes
logits = model(X)                       # (B, 5)
targets = one_hot_multilabel            # (B, 5), values in {0, 1}
loss = F.cross_entropy(logits, targets)


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.10 Fill-It and Fix-It Drills > 🔵 FILL IT: Forward pass (6 min) > 🔵 FIX IT: Tensor shape for batched matmul (8 min)
# ======================================================================

# Goal: apply linear transform W to a batch of sequences
x = torch.randn(B, T, d_in)
W = torch.randn(d_out, d_in)
y = x @ W


# ======================================================================
# Chapter 10: PyTorch Fundamentals > 10.11 Practice Problems > EXERCISE: Build a Regression Model (25 minutes)
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)
X = torch.randn(500, 2)
y = 2 * X[:, 0] - 3 * X[:, 1] + 1 + 0.1 * torch.randn(500)
y = y.unsqueeze(1)  # shape: (500, 1)

# Your model, loss, optimizer, and training loop here

