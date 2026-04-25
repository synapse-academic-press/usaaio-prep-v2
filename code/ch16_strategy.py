"""Round 2 Exam Strategy

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch16-strategy.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 16: Competition Strategy > 16.2 Round 2 Preparation > Round 2 Advanced Topic: Physics-Informed Neural Networks (PINNs) > BUILD IT: Simple PINN in PyTorch
# ======================================================================

import torch
import torch.nn as nn
import numpy as np

class PINN(nn.Module):
    """Physics-Informed Neural Network for u'' + u = 0."""

    def __init__(self):
        super().__init__()
        # Two hidden layers with 32 neurons each
        # Tanh activation — smooth, infinitely differentiable
        # (important: we need second derivatives to exist)
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def physics_loss(model: PINN, x_colloc: torch.Tensor) -> torch.Tensor:
    """Compute PDE residual loss: u'' + u = 0.

    Uses torch.autograd.grad twice to get the second derivative
    of the network output with respect to input x.
    """
    x_colloc = x_colloc.requires_grad_(True)
    u = model(x_colloc)

    # First derivative du/dx via autograd
    du = torch.autograd.grad(u, x_colloc,
                              grad_outputs=torch.ones_like(u),
                              create_graph=True)[0]
    # Second derivative d²u/dx² — differentiate du/dx again
    d2u = torch.autograd.grad(du, x_colloc,
                               grad_outputs=torch.ones_like(du),
                               create_graph=True)[0]

    # PDE residual: u'' + u should equal 0 everywhere
    residual = d2u + u
    return (residual ** 2).mean()

def boundary_loss(model: PINN) -> torch.Tensor:
    """Enforce boundary conditions: u(0) = 0, u(pi/2) = 1."""
    x0 = torch.tensor([[0.0]])
    x1 = torch.tensor([[np.pi / 2]])
    # Squared error at each boundary point
    return (model(x0) - 0.0) ** 2 + (model(x1) - 1.0) ** 2

# --- Training loop ---
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(5000):
    # Sample 100 collocation points uniformly in [0, pi/2]
    x_colloc = torch.rand(100, 1) * (np.pi / 2)

    loss_phys = physics_loss(model, x_colloc)
    loss_bc = boundary_loss(model)
    # lambda = 10 — weight physics loss higher to enforce the ODE
    loss = loss_bc + 10.0 * loss_phys

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# --- Verification: compare with exact solution sin(x) ---
# x_test = torch.linspace(0, np.pi/2, 100).unsqueeze(1)
# u_pred = model(x_test).detach().numpy()
# u_exact = np.sin(x_test.numpy())
# Max absolute error should be < 0.01 after 5000 epochs


# ======================================================================
# Chapter 16: Competition Strategy > 16.5 Debugging in Google Colab > The 5-Step Debugging Protocol
# ======================================================================

def debug_tensor(name: str, t) -> None:
    """Print shape, dtype, and value stats for any tensor."""
    import torch
    if isinstance(t, torch.Tensor):
        print(f"{name}: shape={t.shape}, dtype={t.dtype}, "
              f"min={t.min().item():.4f}, max={t.max().item():.4f}, "
              f"mean={t.mean().item():.4f}, has_nan={t.isnan().any().item()}")
    else:
        print(f"{name}: type={type(t)}, value={t}")

# Usage: debug_tensor("logits", logits)


# ======================================================================
# Chapter 16: Competition Strategy > 16.6 Exam-Day Checklist and Practice Drills > During the Exam > EXERCISE: Debugging Challenge (30 minutes)
# ======================================================================

import torch
import torch.nn as nn

# Bug-hunting exercise: find all 5 bugs
class BuggyNet(nn.Module):
    def __init__(self):
        # BUG 1 is in the next two lines
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = BuggyNet()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    # Simulate a batch: 32 images, 28x28 pixels
    data = torch.randn(32, 1, 28, 28)
    labels = torch.randint(0, 10, (32,))

    # BUG 2 is in the next line
    outputs = model(data)

    loss = criterion(outputs, labels)

    # BUG 3: something is missing before the next line
    loss.backward()
    optimizer.step()

    # BUG 4 is in the next line
    print(f"Epoch {epoch}, Loss: {loss}")

# Evaluation
test_data = torch.randn(100, 1, 28, 28)
# BUG 5: something is missing around the next lines
test_outputs = model(test_data)
predictions = test_outputs.argmax(dim=1)


# ======================================================================
# Chapter 16: Competition Strategy > 16.6 Exam-Day Checklist and Practice Drills > During the Exam > EXERCISE: Debugging Challenge (30 minutes)
# ======================================================================

model.eval()
with torch.no_grad():
    test_outputs = model(test_data.view(100, -1))
    predictions = test_outputs.argmax(dim=1)

