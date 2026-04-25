"""Round 2 Bridge Exam

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch17-practice-test.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.3 Problem 1: Round 1 Deep Learning (CNNs, Backprop) (115 points)
# ======================================================================

import torch
import torch.nn as nn

class BrokenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.conv1(x))     # 32x32 -> 16x16
        x = self.pool(self.conv2(x))     # 16x16 -> 8x8
        x = self.pool(self.conv3(x))     # 8x8 -> 4x4
        x = x.view(x.size(0), -1)
        x = self.sigmoid(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# Training code
model = BrokenCNN()
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=10.0)

for epoch in range(50):
    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)   # labels are integer class indices
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.5 Problem 3: Diffusion + Semi-Supervised (100 points) > Part 3.2: Time-Step Conditioning Architecture (30 points)
# ======================================================================

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor: ...


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.5 Problem 3: Diffusion + Semi-Supervised (100 points) > Part 3.2: Time-Step Conditioning Architecture (30 points)
# ======================================================================

class TimeCondResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int): ...
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor: ...


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.5 Problem 3: Diffusion + Semi-Supervised (100 points) > Part 3.3: Semi-Supervised Shape Classification (40 points, Open-ended)
# ======================================================================

import numpy as np
import torch

def generate_shape_data(
    n_labeled: int = 200,
    n_unlabeled: int = 800,
    n_test: int = 300,
    size: int = 64,
    seed: int = 0,
):
    """Generate 64x64 grayscale images of circles (0), triangles (1),
    rectangles (2). Returns X_lab, y_lab, X_unl, X_test, y_test."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")

    def draw(shape_id):
        img = np.zeros((size, size), dtype=np.float32)
        r = rng.uniform(10, 22)
        cx = rng.uniform(r + 2, size - r - 2)
        cy = rng.uniform(r + 2, size - r - 2)
        if shape_id == 0:  # circle
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        elif shape_id == 1:  # triangle
            theta = rng.uniform(0, 2 * np.pi)
            verts = np.array([
                [cx + r * np.cos(theta + k * 2 * np.pi / 3),
                 cy + r * np.sin(theta + k * 2 * np.pi / 3)]
                for k in range(3)
            ])
            n = 3
            mask = np.zeros_like(xx, dtype=bool)
            j = n - 1
            for i in range(n):
                xi, yi = verts[i]
                xj, yj = verts[j]
                cond = ((yi > yy) != (yj > yy)) & (
                    xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-9) + xi
                )
                mask ^= cond
                j = i
        else:  # rectangle
            w = r * rng.uniform(0.7, 1.3)
            h = r * rng.uniform(0.7, 1.3)
            theta = rng.uniform(0, np.pi)
            dx = xx - cx
            dy = yy - cy
            xr = np.cos(theta) * dx + np.sin(theta) * dy
            yr = -np.sin(theta) * dx + np.cos(theta) * dy
            mask = (np.abs(xr) <= w) & (np.abs(yr) <= h)
        img[mask] = 1.0
        return img

    def make(n, labeled):
        X, y = [], []
        for _ in range(n):
            s = int(rng.integers(0, 3))
            X.append(draw(s))
            y.append(s)
        X = torch.tensor(np.stack(X))[:, None, :, :].float()
        y = torch.tensor(y).long()
        return (X, y) if labeled else (X, None)

    X_lab, y_lab = make(n_labeled, True)
    X_unl, _ = make(n_unlabeled, False)
    X_test, y_test = make(n_test, True)
    return X_lab, y_lab, X_unl, X_test, y_test


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 1: Neural Networks & Backpropagation
# ======================================================================

import torch
import torch.nn as nn

# Define the network with exact weights
model_W1 = torch.tensor([[0.5, -0.3],
                          [0.2,  0.8]], requires_grad=True)
model_b1 = torch.tensor([0.1, -0.1], requires_grad=True)
model_W2 = torch.tensor([[0.4, -0.6]], requires_grad=True)
model_b2 = torch.tensor([0.05], requires_grad=True)

# Input and target
x = torch.tensor([1.0, 0.0])
y = torch.tensor([1.0])

# Forward pass
z1 = model_W1 @ x + model_b1
a1 = torch.relu(z1)
y_hat = model_W2 @ a1 + model_b2

# Loss
loss = 0.5 * (y - y_hat) ** 2

# Backward pass
loss.backward()

# Print gradients
print(f"y_hat = {y_hat.item():.4f}")
print(f"Loss = {loss.item():.5f}")
print(f"dL/dW2 = {model_W2.grad}")
print(f"dL/db2 = {model_b2.grad}")
print(f"dL/dW1 = {model_W1.grad}")
print(f"dL/db1 = {model_b1.grad}")
# Expected:
# y_hat = 0.2300
# Loss = 0.29645
# dL/dW2 = tensor([[-0.4620, -0.0770]])
# dL/db2 = tensor([-0.7700])
# dL/dW1 = tensor([[-0.3080,  0.0000],
#                   [ 0.4620,  0.0000]])
# dL/db1 = tensor([-0.3080,  0.4620])


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 1: Neural Networks & Backpropagation
# ======================================================================

import torch
import torch.nn as nn

class FixedCNN(nn.Module):
    """CNN for 32x32 RGB image classification into 10 classes."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Conv blocks with ReLU activation before pooling
        x = self.pool(self.relu(self.conv1(x)))  # 32x32 -> 16x16
        x = self.pool(self.relu(self.conv2(x)))  # 16x16 -> 8x8
        x = self.pool(self.relu(self.conv3(x)))  # 8x8 -> 4x4
        # Flatten
        x = x.view(x.size(0), -1)  # (batch, 128*4*4)
        # Classifier with ReLU on hidden layer, raw logits out
        x = self.relu(self.fc1(x))
        x = self.fc2(x)  # Raw logits — no activation
        return x

# Corrected training loop
model = FixedCNN()
criterion = nn.CrossEntropyLoss()  # Correct loss for classification
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001  # Reasonable learning rate
)

for epoch in range(50):
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in train_loader:
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)  # labels: integer indices

        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track metrics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    if (epoch + 1) % 10 == 0:
        acc = 100.0 * correct / total
        print(f"Epoch {epoch+1}: loss={running_loss:.3f}, "
              f"acc={acc:.1f}%")
# Expected: accuracy should climb well above 10% within
# the first few epochs, reaching approximately 70-80%+
# depending on the dataset


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 1: Neural Networks & Backpropagation
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ---- Reproducibility ----
torch.manual_seed(42)

# ---- Synthetic data: 500 samples, 128 features, binary ----
X = torch.randn(500, 128)
# Create labels correlated with a linear combination of features
# so the task is learnable
w_true = torch.randn(128)
logits = X @ w_true
y = (logits > logits.median()).long()

# 80/20 train/val split
train_X, val_X = X[:400], X[400:]
train_y, val_y = y[:400], y[400:]

train_loader = DataLoader(
    TensorDataset(train_X, train_y),
    batch_size=32, shuffle=True
)
val_loader = DataLoader(
    TensorDataset(val_X, val_y),
    batch_size=100
)

# ---- Pretrained backbone (simulated) ----
class PretrainedBackbone(nn.Module):
    """Three-layer MLP simulating a pretrained feature extractor."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(128, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 16)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        return x

# ---- Full model: backbone + classification head ----
class FineTuneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = PretrainedBackbone()
        self.head = nn.Linear(16, 2)  # 2-class output

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

model = FineTuneModel()

# ---- Phase 1: Feature extraction (freeze backbone) ----
for param in model.backbone.parameters():
    param.requires_grad = False

optimizer = optim.Adam(model.head.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

def train_epoch(model, loader, optimizer, criterion):
    """Run one training epoch, return average loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        out = model(xb)
        loss = criterion(out, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        correct += (out.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total

print("=== Phase 1: Feature extraction (5 epochs) ===")
for epoch in range(5):
    loss, acc = train_epoch(model, train_loader, optimizer,
                            criterion)
    print(f"Epoch {epoch+1}: loss={loss:.4f}, acc={acc:.4f}")

# ---- Phase 2: Fine-tune last backbone layer + head ----
# Unfreeze layer3 of the backbone
for param in model.backbone.layer3.parameters():
    param.requires_grad = True

# Lower learning rate for fine-tuning
optimizer = optim.Adam([
    {'params': model.backbone.layer3.parameters(), 'lr': 1e-4},
    {'params': model.head.parameters(), 'lr': 5e-4},
])

print("\n=== Phase 2: Fine-tuning (5 epochs) ===")
for epoch in range(5):
    loss, acc = train_epoch(model, train_loader, optimizer,
                            criterion)
    print(f"Epoch {epoch+6}: loss={loss:.4f}, acc={acc:.4f}")
# Expected: loss decreases, accuracy increases across both
# phases; exact values depend on random initialization


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 1: Neural Networks & Backpropagation
# ======================================================================

# ---- Validation evaluation ----
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        out = model(xb)
        preds = out.argmax(1)
        all_preds.append(preds)
        all_labels.append(yb)

all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

# Compute metrics manually (no sklearn)
tp = ((all_preds == 1) & (all_labels == 1)).sum().item()
fp = ((all_preds == 1) & (all_labels == 0)).sum().item()
fn = ((all_preds == 0) & (all_labels == 1)).sum().item()
tn = ((all_preds == 0) & (all_labels == 0)).sum().item()

accuracy = (tp + tn) / (tp + fp + fn + tn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
f1 = (2 * precision * recall / (precision + recall)
      if (precision + recall) > 0 else 0.0)

print(f"\nValidation Metrics:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
# Expected: accuracy approximately 0.7-0.9 depending on
# the random seed and training dynamics


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 1: Neural Networks & Backpropagation
# ======================================================================

import torch
import torch.nn as nn

class My_XOR(nn.Module):
    """XOR gate implemented as a neural network with hand-set weights.

    Decomposition: XOR(a,b) = OR(a,b) - AND(a,b).
    Hidden layer: neuron 0 computes OR, neuron 1 computes AND.
    Output layer: subtracts AND from OR.
    """

    def __init__(self):
        super().__init__()
        # Hidden layer: 2 neurons detecting OR and AND
        self.hidden = nn.Linear(2, 2, bias=True)
        # Output layer: combines OR - AND
        self.output = nn.Linear(2, 1, bias=True)
        self.relu = nn.ReLU()

        # Manually set weights
        with torch.no_grad():
            # Neuron 0: OR gate — w=[1,1], b=-0.5
            # Fires if a+b > 0.5 (true for [0,1], [1,0], [1,1])
            self.hidden.weight[0] = torch.tensor([1.0, 1.0])
            self.hidden.bias[0] = -0.5
            # Neuron 1: AND gate — w=[1,1], b=-1.5
            # Fires if a+b > 1.5 (true only for [1,1])
            self.hidden.weight[1] = torch.tensor([1.0, 1.0])
            self.hidden.bias[1] = -1.5
            # Output: OR - 3*AND (factor of 3 cancels the ReLU scaling)
            self.output.weight[0] = torch.tensor([1.0, -3.0])
            self.output.bias[0] = 0.0

        # Disable gradient tracking — no training
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        h = self.relu(self.hidden(x))
        return self.relu(self.output(h)).squeeze(-1)

# Verify on all 4 input combinations
model = My_XOR()
X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]],
                  dtype=torch.float32)
print(model(X))  # tensor([0.0000, 0.5000, 0.5000, 0.0000])
# Trace through each input:
# [0,0]: hidden=[ReLU(-0.5),ReLU(-1.5)]=[0,0]
#        out=ReLU(0)=0          ≈ 0 ✓ (class 0)
# [0,1]: hidden=[ReLU(0.5),ReLU(-0.5)]=[0.5,0]
#        out=ReLU(0.5)=0.5      > 0 ✓ (class 1)
# [1,0]: hidden=[ReLU(0.5),ReLU(-0.5)]=[0.5,0]
#        out=ReLU(0.5)=0.5      > 0 ✓ (class 1)
# [1,1]: hidden=[ReLU(1.5),ReLU(0.5)]=[1.5,0.5]
#        out=ReLU(1.5-1.5)=0    ≈ 0 ✓ (class 0)


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 2: Linear Attention from Scratch > Part 2.2: Feature Map Design
# ======================================================================

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

x = torch.linspace(-3, 3, 400)
elu = nn.ELU()
y_elu = elu(x)
y_phi = 1 + y_elu

# Plot 1: ELU
plt.figure()
plt.plot(x.numpy(), y_elu.numpy())
plt.title("ELU(x)")
plt.xlabel("x")
plt.ylabel("ELU(x)")
plt.grid(True, alpha=0.3)
plt.savefig("elu.png", dpi=100, bbox_inches="tight")
plt.show()

# Plot 2: phi(x) = 1 + ELU(x)
plt.figure()
plt.plot(x.numpy(), y_phi.numpy())
plt.title(r"$\phi(x) = 1 + \mathrm{ELU}(x)$")
plt.xlabel("x")
plt.ylabel("phi(x)")
plt.grid(True, alpha=0.3)
plt.savefig("phi.png", dpi=100, bbox_inches="tight")
plt.show()


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 2: Linear Attention from Scratch > Part 2.2: Feature Map Design
# ======================================================================

import torch
import torch.nn.functional as F
import torch.nn as nn

torch.manual_seed(0)
T, d = 8, 4
Q = torch.randn(T, d)
K = torch.randn(T, d)

# Standard attention weights
scores = Q @ K.transpose(0, 1) / (d ** 0.5)
A_std = F.softmax(scores, dim=-1)

# Linear attention weights using phi(x) = 1 + ELU(x)
elu = nn.ELU()
phi_Q = 1 + elu(Q)  # (T, d)
phi_K = 1 + elu(K)  # (T, d)
num = phi_Q @ phi_K.transpose(0, 1)  # (T, T), all positive
denom = num.sum(dim=-1, keepdim=True)
A_lin = num / denom

# Compare argmax per row
agree = 0
for i in range(T):
    if A_std[i].argmax().item() == A_lin[i].argmax().item():
        agree += 1
print(f"Row-wise argmax agreement: {agree}/{T}")
# Expected: a majority of rows agree (typical: 5-8/8 on this seed)


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 2: Linear Attention from Scratch > Part 2.4: From-Scratch Implementation (20 points)
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyLinearAttentionRelativePos(nn.Module):
    """Multi-head linear attention with relative positional encoding.

    Feature map: phi(x) = 1 + ELU(x).
    Relative-position table shape: (H, 2T-1, d).
    No nn.MultiheadAttention / nn.TransformerEncoder / HuggingFace.
    """

    def __init__(self, d_model: int, d: int, H: int, T: int):
        super().__init__()
        assert H * d == d_model, "H * d must equal d_model"
        self.d_model = d_model
        self.d = d
        self.H = H
        self.T = T

        # Q, K, V, O projections (no bias)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Feature map
        self.elu = nn.ELU()

        # Relative-positional table: one row per offset in {-(T-1), ..., T-1}
        # Shape: (H, 2T-1, d); one table per head
        self.R = nn.Parameter(torch.zeros(H, 2 * T - 1, d))
        nn.init.normal_(self.R, mean=0.0, std=1.0 / (d ** 0.5))

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        """Feature map phi(x) = 1 + ELU(x)."""
        return 1.0 + self.elu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, T, d_model) -> out: (batch, T, d_model)."""
        B, T, _ = x.shape
        assert T == self.T, "sequence length must match T"
        H, d = self.H, self.d

        # Project and split into (B, H, T, d)
        Q = self.W_q(x).view(B, T, H, d).transpose(1, 2)
        K = self.W_k(x).view(B, T, H, d).transpose(1, 2)
        V = self.W_v(x).view(B, T, H, d).transpose(1, 2)

        # offset[t, j] = j - t + (T - 1), indexes into R
        j_idx = torch.arange(T, device=x.device).view(1, T)
        t_idx = torch.arange(T, device=x.device).view(T, 1)
        offset = (j_idx - t_idx + (T - 1))
        R = self.R[:, offset, :]                                # (H, T, T, d)

        # Shifted key and feature maps
        # K_shift, phi_K_shift: (B, H, T, T, d); phi_Q: (B, H, T, d)
        K_shift = K.unsqueeze(2).expand(B, H, T, T, d) + R.unsqueeze(0)
        phi_K_shift = self.phi(K_shift)
        phi_Q = self.phi(Q)

        # Scores, numerator, denominator, output: out_heads (B, H, T, d)
        scores = torch.einsum("bhtd,bhtjd->bhtj", phi_Q, phi_K_shift)
        numerator = torch.einsum("bhtj,bhjd->bhtd", scores, V)
        denominator = scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        out_heads = numerator / denominator

        out = out_heads.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.W_o(out)


# --- Smoke test ---
torch.manual_seed(0)
d_model, d, H, T = 128, 32, 4, 500
model = MyLinearAttentionRelativePos(d_model=d_model, d=d, H=H, T=T)
x = torch.randn(2, T, d_model)
y = model(x)
print(f"Input shape:  {tuple(x.shape)}")
print(f"Output shape: {tuple(y.shape)}")
# Expected:
#   Input shape:  (2, 500, 128)
#   Output shape: (2, 500, 128)


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.2: Time-Step Conditioning Architecture
# ======================================================================

import math
import torch

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep encoding. t: (B,) ints. Returns (B, dim)."""
    assert dim % 2 == 0, "dim must be even"
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# Test
t = torch.tensor([1, 50, 200, 999])
emb = sinusoidal_time_embedding(t, 128)
print(f"Output shape: {tuple(emb.shape)}")
# Expected: (4, 128)
print(f"Different timesteps yield different embeddings: "
      f"{not torch.allclose(emb[0], emb[1])}")
# Expected: True


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.2: Time-Step Conditioning Architecture
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

class TimeCondResBlock(nn.Module):
    """UNet residual block with additive time-step conditioning."""

    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.time_proj = nn.Linear(t_emb_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, t_emb: torch.Tensor
    ) -> torch.Tensor:
        """x: (B, in_ch, H, W), t_emb: (B, t_emb_dim) -> (B, out_ch, H, W)."""
        h = self.conv1(x)
        h = self.norm1(h)
        # Project t_emb to (B, out_ch) and broadcast to (B, out_ch, 1, 1)
        t_bias = self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + t_bias             # additive conditioning
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = h + self.skip(x)       # residual connection
        return F.silu(h)


# --- Smoke test ---
torch.manual_seed(0)
block = TimeCondResBlock(in_ch=64, out_ch=64, t_emb_dim=128)
x = torch.randn(2, 64, 16, 16)
t_emb = torch.randn(2, 128)
y = block(x, t_emb)
print(f"Input shape:  {tuple(x.shape)}")
print(f"t_emb shape:  {tuple(t_emb.shape)}")
print(f"Output shape: {tuple(y.shape)}")
# Expected:
#   Input shape:  (2, 64, 16, 16)
#   t_emb shape:  (2, 128)
#   Output shape: (2, 64, 16, 16)


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.3: Semi-Supervised Shape Classification
# ======================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

torch.manual_seed(0)
np.random.seed(0)

class ShapeCNN(nn.Module):
    """~100k-parameter CNN for 64x64 grayscale 3-way classification."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),  nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),         # 32x32
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),         # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),         # 8x8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


def train_supervised(model, X, y, epochs=30, lr=1e-3, bs=32, device="cpu"):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def eval_f1(model, X, y, device="cpu"):
    model.eval()
    with torch.no_grad():
        pred = model(X.to(device)).argmax(dim=-1).cpu().numpy()
    return f1_score(y.numpy(), pred, average="macro")


# --- Stratified 5-fold CV on the 200 labeled samples ---
X_lab, y_lab, X_unl, X_test, y_test = generate_shape_data()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
fold_f1 = []
for tr, va in skf.split(X_lab, y_lab):
    model = ShapeCNN()
    train_supervised(model, X_lab[tr], y_lab[tr])
    fold_f1.append(eval_f1(model, X_lab[va], y_lab[va]))

print(f"Param count: {sum(p.numel() for p in ShapeCNN().parameters()):,}")
# Expected: around 100k (exact: ~97k)
print(f"Baseline 5-fold mean macro-F1: {np.mean(fold_f1):.3f} "
      f"(+/- {np.std(fold_f1):.3f})")
# Expected: around 0.50-0.70 depending on seed (200 samples is tight).


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.3: Semi-Supervised Shape Classification
# ======================================================================

# Starting from the baseline model trained on 200 labels
def pseudo_label_round(model, X_unl, tau=0.95, device="cpu"):
    model.eval()
    with torch.no_grad():
        logits = model(X_unl.to(device))
        probs = F.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
    keep = conf > tau
    return X_unl[keep.cpu()], pred[keep].cpu(), keep.float().mean().item()


def run_pseudo_labeling(X_lab, y_lab, X_unl, rounds=3, tau=0.95):
    X_train, y_train = X_lab.clone(), y_lab.clone()
    history = []
    for r in range(rounds):
        model = ShapeCNN()
        train_supervised(model, X_train, y_train)
        X_pl, y_pl, frac = pseudo_label_round(model, X_unl, tau=tau)
        history.append(frac)
        print(f"Round {r+1}: pseudo-labeled fraction = {frac:.2%}")
        X_train = torch.cat([X_lab, X_pl], dim=0)
        y_train = torch.cat([y_lab, y_pl], dim=0)
    return model, history


# Evaluate pseudo-labeled model under 5-fold CV
fold_f1_pl = []
for tr, va in skf.split(X_lab, y_lab):
    model, _ = run_pseudo_labeling(X_lab[tr], y_lab[tr], X_unl, rounds=3)
    fold_f1_pl.append(eval_f1(model, X_lab[va], y_lab[va]))
print(f"Pseudo-labeling 5-fold mean macro-F1: {np.mean(fold_f1_pl):.3f}")
# Expected: higher than baseline, typically 0.60-0.80 depending on seed.


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.3: Semi-Supervised Shape Classification
# ======================================================================

def random_rot90(x: torch.Tensor) -> torch.Tensor:
    """Random rotation by 0/90/180/270 degrees per sample."""
    k = torch.randint(0, 4, (x.size(0),))
    return torch.stack([torch.rot90(x[i], k[i].item(), dims=(-2, -1))
                        for i in range(x.size(0))])


def train_with_consistency(
    X_lab, y_lab, X_unl, epochs=30, lr=1e-3, bs=32,
    lam=1.0, device="cpu",
):
    model = ShapeCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lab_loader = DataLoader(
        TensorDataset(X_lab, y_lab), batch_size=bs, shuffle=True
    )
    unl_loader = DataLoader(
        TensorDataset(X_unl), batch_size=bs, shuffle=True
    )
    for _ in range(epochs):
        model.train()
        unl_iter = iter(unl_loader)
        for xb, yb in lab_loader:
            try:
                (xu,) = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unl_loader)
                (xu,) = next(unl_iter)
            xb, yb, xu = xb.to(device), yb.to(device), xu.to(device)
            xu_aug = random_rot90(xu).to(device)
            opt.zero_grad()
            logits_l = model(xb)
            logits_u = model(xu)
            logits_u_aug = model(xu_aug)
            loss_ce = F.cross_entropy(logits_l, yb)
            probs_u = F.softmax(logits_u, dim=-1)
            probs_u_aug = F.softmax(logits_u_aug, dim=-1)
            loss_cons = ((probs_u - probs_u_aug) ** 2).sum(dim=-1).mean()
            loss = loss_ce + lam * loss_cons
            loss.backward()
            opt.step()
    return model


fold_f1_cons = []
for tr, va in skf.split(X_lab, y_lab):
    model = train_with_consistency(X_lab[tr], y_lab[tr], X_unl)
    fold_f1_cons.append(eval_f1(model, X_lab[va], y_lab[va]))
print(f"Consistency 5-fold mean macro-F1: {np.mean(fold_f1_cons):.3f}")
# Expected: higher than baseline; combining with pseudo-labeling
# typically reaches 0.75-0.90.


# ======================================================================
# Chapter 17: Round 2 Bridge Exam — Deep Learning Under Contest Conditions > 17.6 Detailed Solutions > Solution Problem 3: Diffusion + Semi-Supervised > Part 3.3: Semi-Supervised Shape Classification
# ======================================================================

# Train the best model (consistency + pseudo-labeling) on all 200 labels
best_model = train_with_consistency(X_lab, y_lab, X_unl, epochs=40)

# Predict on held-out test set (treat y_test as hidden until commit)
best_model.eval()
with torch.no_grad():
    y_pred = best_model(X_test).argmax(dim=-1)

macro_f1 = f1_score(y_test.numpy(), y_pred.numpy(), average="macro")
X_baseline = 0.50
X_best = 0.95
if macro_f1 < X_baseline:
    score = 0.0
else:
    score = (macro_f1 - X_baseline) / (X_best - X_baseline) * 100.0

print(f"Test macro-F1:      {macro_f1:.3f}")
print(f"Score_final:        {score:.1f}%")
# Expected: macro-F1 around 0.80-0.92 on the synthetic data,
# Score_final around 65-95%.

