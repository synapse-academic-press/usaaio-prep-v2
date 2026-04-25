"""Convolutional Neural Networks

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch12-cnns.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.4 Building a CNN in PyTorch > BUILD IT: CNN Classifier for CIFAR-10
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ConvBlock(nn.Module):
    """Convolutional block: Conv → BatchNorm → ReLU."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1,
                 padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=kernel_size,
                      stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CIFAR10CNN(nn.Module):
    """
    CNN for CIFAR-10 classification.
    Architecture: 3 conv blocks with max pooling, then 2 FC layers.
    Input shape: (batch, 3, 32, 32)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Feature extractor: conv blocks + pooling
        self.features = nn.Sequential(
            # Block 1: 3 → 32 channels, 32×32 → 16×16
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 2: 32 → 64 channels, 16×16 → 8×8
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 3: 64 → 128 channels, 8×8 → 4×4
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        # Classifier: flatten → FC → FC
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# --- Data loading with augmentation ---
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616))
])

train_data = torchvision.datasets.CIFAR10(
    './data', train=True, download=True, transform=train_transform)
test_data = torchvision.datasets.CIFAR10(
    './data', train=False, download=True, transform=test_transform)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

# --- Training ---
model = CIFAR10CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10,
                                       gamma=0.5)

for epoch in range(20):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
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
    scheduler.step()
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/20 — "
              f"Loss: {total_loss/total:.4f}, "
              f"Acc: {correct/total:.4f}")

# --- Evaluation ---
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {correct/total:.4f}")

# Output (approximate):
# Epoch 5/20 — Loss: ~0.8-1.0, Acc: ~0.70-0.75
# Epoch 10/20 — Loss: ~0.5-0.7, Acc: ~0.78-0.83
# Epoch 15/20 — Loss: ~0.4-0.6, Acc: ~0.82-0.86
# Epoch 20/20 — Loss: ~0.3-0.5, Acc: ~0.84-0.88
# Test Accuracy: ~0.85-0.89


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.5 Object Detection Overview > Computing IoU
# ======================================================================

def compute_iou(box_a: list, box_b: list) -> float:
    """
    Compute IoU between two bounding boxes.
    Each box: [x1, y1, x2, y2] (top-left and bottom-right corners).
    """
    # Intersection coordinates
    x1_inter = max(box_a[0], box_b[0])
    y1_inter = max(box_a[1], box_b[1])
    x2_inter = min(box_a[2], box_b[2])
    y2_inter = min(box_a[3], box_b[3])

    # Intersection area (0 if no overlap)
    inter_w = max(0, x2_inter - x1_inter)
    inter_h = max(0, y2_inter - y1_inter)
    inter_area = inter_w * inter_h

    # Union area = A + B - intersection
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0

# Example
box_pred = [10, 10, 50, 50]   # predicted box
box_true = [20, 15, 55, 45]   # ground truth box
print(f"IoU: {compute_iou(box_pred, box_true):.4f}")
# Output: IoU: 0.5143


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.6 UNet: Encoder-Decoder with Skip Connections > SEE IT: The UNet Architecture > BUILD IT: Simplified UNet in PyTorch
# ======================================================================

import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DoubleConv(nn.Module):
    """Two consecutive Conv-BN-ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleUNet(nn.Module):
    """
    Simplified UNet for image segmentation.
    3 encoder levels, bottleneck, 3 decoder levels.
    Input: (batch, in_channels, H, W)
    Output: (batch, num_classes, H, W)
    """

    def __init__(self, in_channels: int = 1,
                 num_classes: int = 2):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)

        # Decoder (upsampling + skip concatenation)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)  # 256 + 256 from skip
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)  # 128 + 128 from skip
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)   # 64 + 64 from skip

        # Final 1×1 conv to produce class predictions per pixel
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path — save outputs for skip connections
        e1 = self.enc1(x)              # (B, 64, H, W)
        e2 = self.enc2(self.pool(e1))  # (B, 128, H/2, W/2)
        e3 = self.enc3(self.pool(e2))  # (B, 256, H/4, W/4)

        # Bottleneck
        b = self.bottleneck(self.pool(e3))  # (B, 512, H/8, W/8)

        # Decoder path — upsample and concatenate skips
        d3 = self.up3(b)                    # (B, 256, H/4, W/4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))  # concat skips
        d2 = self.up2(d3)                   # (B, 128, H/2, W/2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)                   # (B, 64, H, W)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1)          # (B, num_classes, H, W)


# Verify shapes with a dummy input
model = SimpleUNet(in_channels=1, num_classes=2).to(device)
dummy = torch.randn(1, 1, 128, 128).to(device)
out = model(dummy)
print(f"Input shape:  {dummy.shape}")
print(f"Output shape: {out.shape}")
# Output:
# Input shape:  torch.Size([1, 1, 128, 128])
# Output shape: torch.Size([1, 2, 128, 128])


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.7 Transfer Learning > Two Transfer Learning Strategies > BUILD IT: Fine-Tuning ResNet-18 for a Custom Task
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load a pre-trained ResNet-18
model = torchvision.models.resnet18(weights='IMAGENET1K_V1')

# Freeze all layers initially
for param in model.parameters():
    param.requires_grad = False

# Replace the final FC layer for our task (e.g., 10 classes)
# ResNet-18's fc layer: Linear(512, 1000) → Linear(512, 10)
num_classes = 10
model.fc = nn.Linear(model.fc.in_features, num_classes)
# The new fc layer has requires_grad=True by default

model = model.to(device)

# Use CIFAR-10 as a demonstration dataset
# Resize to 224×224 because ResNet expects that input size
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),  # CIFAR-10 channel means
                         (0.2470, 0.2435, 0.2616))   # CIFAR-10 channel stds
])

train_data = torchvision.datasets.CIFAR10(
    './data', train=True, download=True, transform=transform)
test_data = torchvision.datasets.CIFAR10(
    './data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128, shuffle=False)

# Phase 1: Train only the new head (feature extraction)
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

model.train()
for epoch in range(3):
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
    print(f"Phase 1 — Epoch {epoch+1}/3, "
          f"Acc: {correct/total:.4f}")

# Phase 2: Unfreeze last few layers and fine-tune
# Unfreeze layer4 (the last residual block)
for param in model.layer4.parameters():
    param.requires_grad = True

# Use a smaller learning rate for fine-tuning
optimizer = optim.Adam([
    {'params': model.layer4.parameters(), 'lr': 1e-4},
    {'params': model.fc.parameters(), 'lr': 1e-3}
])

for epoch in range(5):
    model.train()
    correct, total = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
    print(f"Phase 2 — Epoch {epoch+1}/5, "
          f"Acc: {correct/total:.4f}")

# Evaluate
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        correct += (output.argmax(1) == labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {correct/total:.4f}")

# Output (approximate):
# Phase 1 — Epoch 1/3, Acc: ~0.80-0.85
# Phase 1 — Epoch 3/3, Acc: ~0.88-0.92
# Phase 2 — Epoch 1/5, Acc: ~0.90-0.93
# Phase 2 — Epoch 5/5, Acc: ~0.93-0.96
# Test Accuracy: ~0.92-0.95


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.8 Inverse Problems via CNNs > 12.8.5 Generating Synthetic Training Data > BUILD IT: Synthetic Central-Field Data Generator
# ======================================================================

import numpy as np

def sample_source_location(rng: np.random.Generator,
                           low: float = -0.7,
                           high: float = 0.7) -> np.ndarray:
    """
    Draw a source location uniformly from [low, high]^2.
    We keep the source away from the domain edges so that
    the 64x64 grid captures the full radial structure.
    """
    return rng.uniform(low, high, size=2)


def sample_magnitude_function(rng: np.random.Generator):
    """
    Return a random scalar function f_s(r) drawn from a
    mixture of plausible families: inverse power, exponential
    decay, linear-then-saturating, and a mild polynomial.

    The returned callable takes an array of distances and
    returns the field magnitude at each distance.
    """
    family = rng.integers(0, 4)

    if family == 0:
        # Inverse power: a / r^p for p in [1.3, 2.5]
        a = rng.uniform(0.5, 2.0)
        p = rng.uniform(1.3, 2.5)
        return lambda r: a / np.maximum(r, 1e-3) ** p

    if family == 1:
        # Exponential decay: a * exp(-k r)
        a = rng.uniform(1.0, 3.0)
        k = rng.uniform(0.5, 2.5)
        return lambda r: a * np.exp(-k * r)

    if family == 2:
        # Linear-saturating: a * r / (1 + b r)
        a = rng.uniform(0.5, 2.0)
        b = rng.uniform(0.3, 1.2)
        return lambda r: a * r / (1.0 + b * r)

    # family == 3
    # Mild polynomial: c0 + c1 r + c2 r^2
    c0 = rng.uniform(0.3, 1.2)
    c1 = rng.uniform(-0.5, 0.5)
    c2 = rng.uniform(-0.3, 0.3)
    return lambda r: np.maximum(c0 + c1 * r + c2 * r ** 2, 1e-3)


def evaluate_field(source: np.ndarray,
                   f_mag,
                   grid_size: int = 64,
                   domain: tuple = (-1.0, 1.0),
                   eps: float = 1e-6) -> np.ndarray:
    """
    Evaluate the central vector field on a grid_size x grid_size grid
    over [domain[0], domain[1]]^2.

    Returns tensor of shape (grid_size, grid_size, 2), where the last
    axis indexes (F_x, F_y).
    """
    xs = np.linspace(domain[0], domain[1], grid_size)
    ys = np.linspace(domain[0], domain[1], grid_size)
    # Build a (G, G, 2) array of grid positions
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    grid = np.stack([X, Y], axis=-1)

    # Displacement from source to each grid point
    disp = grid - source  # shape (G, G, 2)
    dist = np.linalg.norm(disp, axis=-1)  # shape (G, G)
    dist_safe = np.maximum(dist, eps)

    unit = disp / dist_safe[..., None]  # shape (G, G, 2)
    mag = f_mag(dist_safe)               # shape (G, G)

    return mag[..., None] * unit         # shape (G, G, 2)


def evaluate_magnitudes_at_radii(f_mag,
                                 n_radii: int = 100) -> np.ndarray:
    """
    Evaluate f_s at the predefined radii r_i = 0.02 + 0.02 i,
    i = 0, ..., n_radii - 1.
    """
    radii = 0.02 + 0.02 * np.arange(n_radii)
    return f_mag(radii)


def make_dataset(n_samples: int,
                 seed: int = 0,
                 noise_sigma: float = 0.0):
    """
    Build n_samples of (field, source, magnitude_targets) tuples.

    field           : (n_samples, 64, 64, 2) float32
    source          : (n_samples, 2) float32
    mag_targets     : (n_samples, 100) float32

    Optional Gaussian noise N(0, noise_sigma^2) is added to each
    observed field component to mimic measurement error.
    """
    rng = np.random.default_rng(seed)
    fields = np.empty((n_samples, 64, 64, 2), dtype=np.float32)
    sources = np.empty((n_samples, 2), dtype=np.float32)
    mags = np.empty((n_samples, 100), dtype=np.float32)

    for s in range(n_samples):
        src = sample_source_location(rng)
        f_mag = sample_magnitude_function(rng)
        field = evaluate_field(src, f_mag)
        if noise_sigma > 0:
            field = field + rng.normal(0, noise_sigma,
                                       size=field.shape).astype(np.float32)
        fields[s] = field
        sources[s] = src
        mags[s] = evaluate_magnitudes_at_radii(f_mag)

    return fields, sources, mags


# Smoke test
if __name__ == "__main__":
    X, src, mag = make_dataset(n_samples=4, seed=42)
    print("fields:", X.shape, X.dtype)
    print("sources:", src.shape, src[0])
    print("mag targets (first 5):", mag[0, :5])
    # Output (approximate):
    # fields: (4, 64, 64, 2) float32
    # sources: (4, 2) [ x0  y0 ]
    # mag targets (first 5): [ ~f(0.02)  ~f(0.04)  ~f(0.06)  ... ]


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.8 Inverse Problems via CNNs > 12.8.6 Building the Baseline CNN > BUILD IT: Baseline CNN for the Inverse Problem
# ======================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CentralFieldCNN(nn.Module):
    """
    Baseline CNN for Round 2 Problem 2.
    Input:  (B, 2, 64, 64)   -- (F_x, F_y) as two channels
    Output: (B, 102)         -- [x_s, y_s, f(r_0), ..., f(r_99)]
    """

    def __init__(self, out_dim: int = 102):
        super().__init__()
        # Stack of Conv2d + BN + ReLU with stride-2 downsampling
        # 64 -> 32 -> 16 -> 8 -> 4 spatial
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),   # 32x32

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),   # 16x16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),  # 8x8

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                     # (B, 256, 1, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return self.head(z)


def central_field_loss(pred: torch.Tensor,
                       y_source: torch.Tensor,
                       y_mag: torch.Tensor,
                       w_src: float = 1.0,
                       w_field: float = 3e-6) -> torch.Tensor:
    """
    Training loss mirroring the exam's evaluation metric.

    error_source : L1 on (x_s, y_s)
    error_field  : MSE on the 100 magnitude targets
    (The exam uses RMSE for field error; MSE gives better gradients
    and minimizing MSE also minimizes RMSE.)

    Weights approximately match 10^3 * err_src + 3e-3 * err_field
    after normalization by the number of outputs.
    """
    pred_src, pred_mag = pred[:, :2], pred[:, 2:]
    err_src = (pred_src - y_source).abs().sum(dim=1).mean()
    err_mag = ((pred_mag - y_mag) ** 2).mean()
    return w_src * err_src + w_field * err_mag


def to_tensor_dataset(fields: np.ndarray,
                      sources: np.ndarray,
                      mags: np.ndarray) -> TensorDataset:
    """
    Convert NumPy arrays from the data generator into a TensorDataset
    with the correct PyTorch layout: channels-first (B, 2, 64, 64).
    """
    # (N, 64, 64, 2) -> (N, 2, 64, 64)
    X = torch.from_numpy(np.transpose(fields, (0, 3, 1, 2))).float()
    y_src = torch.from_numpy(sources).float()
    y_mag = torch.from_numpy(mags).float()
    return TensorDataset(X, y_src, y_mag)


def train_baseline(train_ds, val_ds,
                   epochs: int = 8,
                   batch_size: int = 64,
                   lr: float = 1e-3):
    """Standard training loop for the baseline CNN."""
    model = CentralFieldCNN().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=0)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for X, y_src, y_mag in train_loader:
            X = X.to(device)
            y_src = y_src.to(device)
            y_mag = y_mag.to(device)
            opt.zero_grad()
            pred = model(X)
            loss = central_field_loss(pred, y_src, y_mag)
            loss.backward()
            opt.step()
            running += loss.item() * X.size(0)
        running /= len(train_ds)

        # Validation pass: report the exam's metric components
        model.eval()
        v_src, v_field = 0.0, 0.0
        with torch.no_grad():
            for X, y_src, y_mag in val_loader:
                X = X.to(device)
                y_src = y_src.to(device)
                y_mag = y_mag.to(device)
                pred = model(X)
                v_src += (pred[:, :2] - y_src).abs().sum().item()
                se = ((pred[:, 2:] - y_mag) ** 2).mean(dim=1)
                v_field += se.sqrt().sum().item()
        v_src /= len(val_ds)
        v_field /= len(val_ds)
        combined = 1e3 * v_src + 3e-3 * v_field

        print(f"epoch {epoch+1:2d} | train {running:.4f} | "
              f"val err_src {v_src:.4f} | "
              f"val err_field {v_field:.4f} | "
              f"combined {combined:.2f}")

    return model


# --- Putting it together ---
if __name__ == "__main__":
    train_fields, train_src, train_mag = make_dataset(10_000, seed=1)
    val_fields, val_src, val_mag = make_dataset(2_000, seed=2)

    train_ds = to_tensor_dataset(train_fields, train_src, train_mag)
    val_ds = to_tensor_dataset(val_fields, val_src, val_mag)

    model = train_baseline(train_ds, val_ds, epochs=8)

# Output (approximate, seed-dependent):
# epoch 1 | train ~0.20 | err_src ~0.10 | err_field ~8.0 | combined ~124
# epoch 4 | train ~0.05 | err_src ~0.04 | err_field ~3.2 | combined ~50
# epoch 8 | train ~0.02 | err_src ~0.02 | err_field ~1.8 | combined ~25


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.8 Inverse Problems via CNNs > 12.8.9 Complete Two-Stage Pipeline
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceNet(nn.Module):
    """Stage 1: predict the source location from the raw vector field."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(2, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(True),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def build_condition_channels(field: torch.Tensor,
                             src: torch.Tensor,
                             domain: tuple = (-1.0, 1.0),
                             eps: float = 1e-6) -> torch.Tensor:
    """
    Given a batch of vector fields of shape (B, 2, 64, 64) and a
    predicted source of shape (B, 2), build two extra channels:

        - distance map d_ij = || r_ij - r_s ||
        - radial projection r_signed = F_ij . u_ij
          where u_ij is the unit vector from src to grid point

    Return tensor of shape (B, 4, 64, 64):
        [F_x, F_y, d, r_signed]
    """
    B, _, H, W = field.shape
    device = field.device
    xs = torch.linspace(domain[0], domain[1], W, device=device)
    ys = torch.linspace(domain[0], domain[1], H, device=device)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
    grid = torch.stack([X, Y], dim=0).unsqueeze(0)  # (1, 2, H, W)

    disp = grid - src.view(B, 2, 1, 1)              # (B, 2, H, W)
    dist = torch.linalg.norm(disp, dim=1, keepdim=True)  # (B, 1, H, W)
    dist_safe = dist.clamp(min=eps)
    unit = disp / dist_safe                         # (B, 2, H, W)
    # Radial projection of the observed field
    r_signed = (field * unit).sum(dim=1, keepdim=True)   # (B, 1, H, W)
    return torch.cat([field, dist, r_signed], dim=1)     # (B, 4, H, W)


class MagnitudeNet(nn.Module):
    """
    Stage 2: predict f_s(r_0..r_99) given the vector field and
    a predicted source location (via the 4-channel condition input).
    """

    def __init__(self, out_dim: int = 100):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(True),
            nn.Linear(256, out_dim),
        )

    def forward(self, field: torch.Tensor,
                src: torch.Tensor) -> torch.Tensor:
        cond = build_condition_channels(field, src)
        return self.head(self.features(cond))


def train_two_stage(train_ds, val_ds,
                    epochs_src: int = 6,
                    epochs_mag: int = 10,
                    batch_size: int = 64,
                    lr: float = 1e-3):
    """Train SourceNet first, then MagnitudeNet conditioned on it."""
    src_net = SourceNet().to(device)
    mag_net = MagnitudeNet().to(device)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0)

    # --- Stage 1: train source prediction ---
    opt = torch.optim.Adam(src_net.parameters(), lr=lr)
    for epoch in range(epochs_src):
        src_net.train()
        for X, y_src, _ in train_loader:
            X, y_src = X.to(device), y_src.to(device)
            opt.zero_grad()
            pred_src = src_net(X)
            loss = (pred_src - y_src).abs().sum(dim=1).mean()
            loss.backward()
            opt.step()
        print(f"[src] epoch {epoch+1}/{epochs_src}")

    # --- Stage 2: train magnitude conditioned on predicted source ---
    # Use predicted source (not ground truth) to avoid train/test skew.
    opt = torch.optim.Adam(mag_net.parameters(), lr=lr)
    for epoch in range(epochs_mag):
        mag_net.train()
        src_net.eval()
        for X, _, y_mag in train_loader:
            X, y_mag = X.to(device), y_mag.to(device)
            with torch.no_grad():
                pred_src = src_net(X)
            opt.zero_grad()
            pred_mag = mag_net(X, pred_src)
            loss = F.mse_loss(pred_mag, y_mag)
            loss.backward()
            opt.step()
        print(f"[mag] epoch {epoch+1}/{epochs_mag}")

    return src_net, mag_net


def predict_two_stage(src_net, mag_net, fields_np):
    """
    Run the two-stage pipeline on a NumPy tensor of shape
    (N, 64, 64, 2) and return (sources, magnitudes) as NumPy arrays.
    """
    src_net.eval(); mag_net.eval()
    X = torch.from_numpy(np.transpose(fields_np, (0, 3, 1, 2))).float()
    outs_src, outs_mag = [], []
    with torch.no_grad():
        for i in range(0, X.size(0), 64):
            xb = X[i:i+64].to(device)
            s = src_net(xb)
            m = mag_net(xb, s)
            outs_src.append(s.cpu())
            outs_mag.append(m.cpu())
    return (torch.cat(outs_src).numpy(),
            torch.cat(outs_mag).numpy())


# ======================================================================
# Chapter 12: Convolutional Neural Networks > 12.9 Practice Problems > EXERCISE: Convolution by Hand (15 minutes) > EXERCISE: Implement a Residual Block (25 minutes)
# ======================================================================

import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    Basic residual block with optional projection shortcut.
    Matches the structure used in ResNet-18 and ResNet-34.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1):
        super().__init__()
        # Main path: two 3×3 convolutions
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Shortcut: identity if dims match, else 1×1 projection
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)  # skip connection
        return out

# Test
block = ResidualBlock(64, 128, stride=2)
x = torch.randn(4, 64, 32, 32)
print(block(x).shape)
# Output: torch.Size([4, 128, 16, 16])

