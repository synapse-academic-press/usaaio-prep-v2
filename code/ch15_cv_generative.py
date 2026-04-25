"""Computer Vision and Generative Models

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch15-cv-generative.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.1 Autoencoders > Choosing the Bottleneck Dimension > BUILD IT: Simple Autoencoder for MNIST
# ======================================================================

"""Autoencoder for MNIST digit reconstruction."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# --- Device setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Data ---
transform = transforms.Compose([
    transforms.ToTensor(),  # Converts [0,255] uint8 to [0,1] float32
])
train_data = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

# --- Model ---
class Autoencoder(nn.Module):
    """Fully connected autoencoder with a 32-D bottleneck."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 32):
        super().__init__()
        # Encoder: 784 → 256 → 64 → 32
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        # Decoder: 32 → 64 → 256 → 784
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid(),  # Output in [0, 1] to match pixel range
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)          # Compress to latent code
        x_hat = self.decoder(z)      # Reconstruct from code
        return x_hat

model = Autoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()  # Reconstruction loss

# --- Training ---
for epoch in range(5):
    total_loss = 0.0
    for images, _ in train_loader:  # Labels ignored — unsupervised
        # Flatten 28x28 images to 784-D vectors
        x = images.view(images.size(0), -1).to(device)

        x_hat = model(x)             # Forward pass
        loss = loss_fn(x_hat, x)     # Compare reconstruction to original

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    avg_loss = total_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/5  Loss: {avg_loss:.4f}")

# Output (approximate — values depend on random initialization):
# Epoch 1/5  Loss: 0.04XX
# Epoch 2/5  Loss: 0.02XX
# Epoch 3/5  Loss: 0.01XX
# Epoch 4/5  Loss: 0.01XX
# Epoch 5/5  Loss: 0.01XX


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.2 Variational Autoencoders (VAE) > The Reparameterization Trick > SEE IT: Reparameterization Trick
# ======================================================================

std = torch.exp(0.5 * log_var)   # Convert log-variance to std dev
eps = torch.randn_like(std)       # Sample epsilon from N(0, I)
z = mu + std * eps                # Reparameterized sample


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.2 Variational Autoencoders (VAE) > The β-VAE Variant > BUILD IT: VAE for MNIST
# ======================================================================

"""Variational Autoencoder for MNIST with reparameterization trick."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Data ---
train_data = datasets.MNIST(
    root="./data", train=True, download=True,
    transform=transforms.ToTensor(),
)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

# --- Model ---
class VAE(nn.Module):
    """Variational autoencoder with Gaussian latent space."""

    def __init__(self, input_dim: int = 784, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder outputs mu and log_var (not sigma directly)
        self.enc_fc1 = nn.Linear(input_dim, 256)
        self.enc_fc2 = nn.Linear(256, 128)
        self.fc_mu = nn.Linear(128, latent_dim)       # Mean vector
        self.fc_logvar = nn.Linear(128, latent_dim)    # Log-variance vector

        # Decoder
        self.dec_fc1 = nn.Linear(latent_dim, 128)
        self.dec_fc2 = nn.Linear(128, 256)
        self.dec_fc3 = nn.Linear(256, input_dim)

    def encode(self, x: torch.Tensor):
        """Encode input to latent distribution parameters."""
        h = F.relu(self.enc_fc1(x))
        h = F.relu(self.enc_fc2(h))
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor):
        """Sample z using reparameterization: z = mu + sigma * epsilon."""
        std = torch.exp(0.5 * log_var)  # sigma = exp(0.5 * log(sigma^2))
        eps = torch.randn_like(std)     # epsilon ~ N(0, I)
        return mu + std * eps           # Differentiable sampling

    def decode(self, z: torch.Tensor):
        """Decode latent code to reconstruction."""
        h = F.relu(self.dec_fc1(z))
        h = F.relu(self.dec_fc2(h))
        return torch.sigmoid(self.dec_fc3(h))

    def forward(self, x: torch.Tensor):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decode(z)
        return x_hat, mu, log_var


def vae_loss(x: torch.Tensor, x_hat: torch.Tensor,
             mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """ELBO loss = reconstruction (BCE) + KL divergence."""
    # Reconstruction: binary cross-entropy per pixel, summed over features
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum")
    # KL divergence: closed-form for Gaussian q vs. standard normal prior
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon + kl


model = VAE(latent_dim=16).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    total_loss = 0.0
    for images, _ in train_loader:
        x = images.view(images.size(0), -1).to(device)

        x_hat, mu, log_var = model(x)
        loss = vae_loss(x, x_hat, mu, log_var)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg = total_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/10  Avg loss: {avg:.1f}")

# --- Generate new digits by sampling from the prior ---
with torch.no_grad():
    z_sample = torch.randn(16, 16).to(device)  # 16 samples from N(0,I)
    generated = model.decode(z_sample)
    # generated.shape: (16, 784) — each row is a generated digit image

# Output (approximate):
# Epoch 1/10  Avg loss: 17X.X
# Epoch 2/10  Avg loss: 15X.X
# ...
# Epoch 10/10 Avg loss: 11X.X


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.2 Variational Autoencoders (VAE) > Generating New Samples
# ======================================================================

with torch.no_grad():
    z = torch.randn(16, 16).to(device)   # 16 samples from N(0, I)
    generated = model.decode(z)            # Decode to image space
    # generated.shape: (16, 784) — reshape to (16, 1, 28, 28) for display


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.3 Generative Adversarial Networks (GANs) > GAN Architecture Variants > BUILD IT: Simple GAN for MNIST
# ======================================================================

"""Simple GAN that generates MNIST digits from random noise."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Data ---
train_data = datasets.MNIST(
    root="./data", train=True, download=True,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # Scale to [-1, 1]
    ]),
)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

LATENT_DIM = 64   # Dimension of noise vector z
IMG_DIM = 784     # 28 * 28

# --- Generator ---
class Generator(nn.Module):
    """Maps random noise z to a 784-D image vector."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, IMG_DIM),
            nn.Tanh(),  # Output in [-1, 1] to match normalized images
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# --- Discriminator ---
class Discriminator(nn.Module):
    """Classifies a 784-D image vector as real (1) or fake (0)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMG_DIM, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # Output probability in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


G = Generator().to(device)
D = Discriminator().to(device)
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
criterion = nn.BCELoss()

# --- Training ---
for epoch in range(20):
    d_loss_sum, g_loss_sum = 0.0, 0.0
    for real_imgs, _ in train_loader:
        batch_size = real_imgs.size(0)
        real = real_imgs.view(batch_size, -1).to(device)

        # Labels for real and fake
        ones = torch.ones(batch_size, 1, device=device)
        zeros = torch.zeros(batch_size, 1, device=device)

        # ---- Train Discriminator ----
        z = torch.randn(batch_size, LATENT_DIM, device=device)
        fake = G(z).detach()  # Detach so gradients don't flow to G

        d_real = D(real)
        d_fake = D(fake)
        loss_D = criterion(d_real, ones) + criterion(d_fake, zeros)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # ---- Train Generator ----
        z = torch.randn(batch_size, LATENT_DIM, device=device)
        fake = G(z)
        d_fake = D(fake)
        # G wants D to classify fake as real (label = 1)
        loss_G = criterion(d_fake, ones)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        d_loss_sum += loss_D.item()
        g_loss_sum += loss_G.item()

    n_batches = len(train_loader)
    print(f"Epoch {epoch+1}/20  D_loss: {d_loss_sum/n_batches:.3f}"
          f"  G_loss: {g_loss_sum/n_batches:.3f}")

# Output (approximate — GAN losses fluctuate):
# Epoch 1/20  D_loss: 0.XXX  G_loss: X.XXX
# ...
# Epoch 20/20 D_loss: 0.XXX  G_loss: X.XXX


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.4 Denoising Diffusion Probabilistic Models (DDPM) > Training Algorithm > BUILD IT: DDPM Training Step
# ======================================================================

"""Core training step for a Denoising Diffusion Probabilistic Model."""
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Noise schedule ---
T = 1000
beta = torch.linspace(1e-4, 0.02, T, device=device)  # Linear schedule
alpha = 1.0 - beta
alpha_bar = torch.cumprod(alpha, dim=0)  # Cumulative product: ᾱₜ


class SimpleNoiseNet(nn.Module):
    """Toy noise prediction network for demonstration.

    A real DDPM uses a UNet with time embeddings.
    This MLP shows the training logic without architecture complexity.
    """

    def __init__(self, data_dim: int = 2, hidden: int = 128):
        super().__init__()
        # Timestep is concatenated as an extra input dimension
        self.net = nn.Sequential(
            nn.Linear(data_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the noise given noisy input and timestep."""
        # Normalize timestep to [0, 1] and concatenate
        t_norm = t.float().unsqueeze(-1) / T
        inp = torch.cat([x_t, t_norm], dim=-1)
        return self.net(inp)


def ddpm_training_step(
    x_0: torch.Tensor,
    model: nn.Module,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """One training step for DDPM.

    Args:
        x_0: clean data, shape (B, D)
        model: noise prediction network
        alpha_bar: cumulative product schedule, shape (T,)

    Returns:
        MSE loss between predicted and actual noise
    """
    batch_size = x_0.size(0)

    # Step 1: Sample random timesteps for each data point
    t = torch.randint(0, len(alpha_bar), (batch_size,), device=x_0.device)

    # Step 2: Sample Gaussian noise
    eps = torch.randn_like(x_0)

    # Step 3: Create noisy data using the forward process
    # x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
    ab_t = alpha_bar[t].unsqueeze(-1)  # Shape: (B, 1) for broadcasting
    x_t = torch.sqrt(ab_t) * x_0 + torch.sqrt(1.0 - ab_t) * eps

    # Step 4: Predict the noise
    eps_pred = model(x_t, t)

    # Step 5: MSE loss between predicted and actual noise
    loss = nn.functional.mse_loss(eps_pred, eps)
    return loss


# --- Demo: train on 2D Gaussian mixture ---
torch.manual_seed(42)   # reproducibility for the printed output below
# Create toy data: two clusters
cluster1 = torch.randn(500, 2) * 0.3 + 2.0
cluster2 = torch.randn(500, 2) * 0.3 - 2.0
data = torch.cat([cluster1, cluster2]).to(device)

model = SimpleNoiseNet(data_dim=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(2000):
    # Sample a random batch
    idx = torch.randint(0, len(data), (64,))
    x_0 = data[idx]

    loss = ddpm_training_step(x_0, model, alpha_bar)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (step + 1) % 500 == 0:
        print(f"Step {step+1}/2000  Loss: {loss.item():.4f}")

# Output (approximate, with torch.manual_seed(42) set
# before the training loop):
# Step 500/2000   Loss: 0.25-0.35
# Step 1000/2000  Loss: 0.15-0.25
# Step 1500/2000  Loss: 0.15-0.25
# Step 2000/2000  Loss: 0.15-0.25
# Last-100-step average: ~0.20
#
# Loss starts near 1.0 (an untrained network predicting
# zero gives E[||eps||^2]/D ~ 1 for unit-variance noise)
# and decreases as the network learns to predict eps from
# the noisy input and timestep. Each step samples a fresh
# random t in [1, T], so the per-step loss varies; a
# moving average across 50-100 steps shows the trend
# cleanly.


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.4 Denoising Diffusion Probabilistic Models (DDPM) > 15.4.2 Time-Step Conditioning > BUILD IT: Sinusoidal Embedding + UNet Residual Block
# ======================================================================

"""Time-step conditioning: sinusoidal embedding + MLP + injected
into a UNet-style residual block.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional encoding for timesteps.

    Args:
        t: integer timesteps, shape (B,)
        dim: embedding dimension (should be even; typically 128 or 256)

    Returns:
        embedding of shape (B, dim) where half are sin and half are cos
    """
    # Precompute log-linearly spaced frequencies
    half = dim // 2
    # exponents: 0, 1, ..., half-1 scaled by -log(10000) / half
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    # Shape: (B, 1) * (half,) -> (B, half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    # Concatenate sin and cos along the last dim -> (B, dim)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimeConditionedResBlock(nn.Module):
    """UNet residual block with addition-style time conditioning.

    Architecture:
      input -> conv1 -> groupnorm -> + time_proj(e_t) -> SiLU
            -> conv2 -> groupnorm -> + skip(input) -> SiLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        groups: int = 8,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        # Per-block head: project shared time embedding to this block's width
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        # Skip connection: 1x1 conv if channel count changes
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, e_t: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with time conditioning.

        Args:
            x: feature map, shape (B, in_channels, H, W)
            e_t: shared time embedding, shape (B, time_emb_dim)

        Returns:
            output features, shape (B, out_channels, H, W)
        """
        h = self.conv1(x)
        h = self.norm1(h)
        # Project time embedding: (B, time_emb_dim) -> (B, out_channels)
        # Reshape to (B, out_channels, 1, 1) for broadcasting over H, W
        t_bias = self.time_proj(e_t).unsqueeze(-1).unsqueeze(-1)
        # ADDITION-STYLE CONDITIONING: broadcast add into feature map
        h = h + t_bias
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        # Residual connection
        h = h + self.skip(x)
        return F.silu(h)


class TimeEmbeddingHead(nn.Module):
    """Shared head: sinusoidal embedding followed by a small MLP."""

    def __init__(self, base_dim: int = 128, emb_dim: int = 512):
        super().__init__()
        self.base_dim = base_dim
        self.mlp = nn.Sequential(
            nn.Linear(base_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Integer timesteps -> learned embedding of shape (B, emb_dim)."""
        return self.mlp(sinusoidal_time_embedding(t, self.base_dim))


# --- Demo: run one forward pass ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
B = 4  # batch size
C = 64  # channels inside a UNet block
H, W = 32, 32  # spatial dimensions
BASE_DIM = 128
EMB_DIM = 512

# Build the shared time head and one conditioned block
time_head = TimeEmbeddingHead(base_dim=BASE_DIM, emb_dim=EMB_DIM).to(device)
block = TimeConditionedResBlock(
    in_channels=C, out_channels=C, time_emb_dim=EMB_DIM
).to(device)

# Sample a random batch of noisy features and random timesteps
x = torch.randn(B, C, H, W, device=device)
t = torch.randint(0, 1000, (B,), device=device)

# Shared time embedding for the whole batch
e_t = time_head(t)

# Inject into the UNet block
y = block(x, e_t)

print(f"x shape:   {tuple(x.shape)}")
print(f"t shape:   {tuple(t.shape)}  (integer timesteps)")
print(f"e_t shape: {tuple(e_t.shape)}  (shared time embedding)")
print(f"y shape:   {tuple(y.shape)}  (block output, same spatial shape as x)")

# Verify that different timesteps produce different outputs for the same input
x_fixed = torch.randn(1, C, H, W, device=device)
e_t_early = time_head(torch.tensor([10], device=device))
e_t_late = time_head(torch.tensor([900], device=device))
y_early = block(x_fixed, e_t_early)
y_late = block(x_fixed, e_t_late)
diff = (y_early - y_late).abs().mean().item()
print(f"Mean abs diff between t=10 and t=900 outputs: {diff:.4f}")

# Expected output (approximate — depends on random initialization):
# x shape:   (4, 64, 32, 32)
# t shape:   (4,)  (integer timesteps)
# e_t shape: (4, 512)  (shared time embedding)
# y shape:   (4, 64, 32, 32)  (block output, same spatial shape as x)
# Mean abs diff between t=10 and t=900 outputs: 0.0XXX
# (Non-zero — confirms the block is actually conditioned on t.)


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.6 Adversarial Attacks > Why Do Adversarial Examples Exist? > BUILD IT: FGSM Attack on MNIST
# ======================================================================

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Generate adversarial examples using FGSM.

    Args:
        model: trained classifier (eval mode, but grads enabled)
        x: input images, shape (B, C, H, W), values in [0, 1]
        y: true labels, shape (B,)
        epsilon: perturbation budget (L-infinity)

    Returns:
        x_adv: adversarial images, shape (B, C, H, W)
    """
    # Clone input and enable gradient tracking
    x_adv = x.clone().detach().requires_grad_(True)

    # Forward pass — compute loss w.r.t. true label
    logits = model(x_adv)
    loss = nn.CrossEntropyLoss()(logits, y)

    # Backward pass — gradient flows to INPUT, not weights
    loss.backward()

    # FGSM perturbation: step in the sign direction of input gradient
    perturbation = epsilon * x_adv.grad.sign()

    # Apply perturbation and clamp to valid pixel range
    x_adv = torch.clamp(x + perturbation, 0.0, 1.0)

    return x_adv.detach()


# --- Example usage (assumes a trained MNIST classifier) ---
# model.eval()
# x_adv = fgsm_attack(model, images, labels, epsilon=0.1)
#
# pred_clean = model(images).argmax(dim=1)
# pred_adv = model(x_adv).argmax(dim=1)
#
# clean_acc = (pred_clean == labels).float().mean()
# adv_acc = (pred_adv == labels).float().mean()
# print(f"Clean accuracy:       {clean_acc:.2%}")
# print(f"Adversarial accuracy: {adv_acc:.2%}")
#
# Expected behavior: clean accuracy ~98%, adversarial accuracy
# drops to ~30-50% at epsilon=0.1, depending on model architecture.


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.8 Contrastive Learning and CLIP > CLIP at USAAIO > BUILD IT: CLIP-Style Contrastive Training Loop
# ======================================================================

"""
CLIP-style contrastive training loop using pretrained
HuggingFace encoders. Trains projection heads to align
image and text embeddings in a shared space.
Runs in Google Colab with:
  !pip install transformers pillow
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    BertTokenizer, BertModel,
    ViTModel, ViTImageProcessor,
)
from PIL import Image
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available()
                      else "cpu")


class CLIPModel(nn.Module):
    """
    Simplified CLIP: frozen BERT + frozen ViT with
    trainable projection heads that map both modalities
    into a shared 256-dimensional embedding space.
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        # Load and freeze pretrained encoders
        self.text_encoder = BertModel.from_pretrained(
            "bert-base-uncased"
        )
        self.image_encoder = ViTModel.from_pretrained(
            "google/vit-base-patch16-224"
        )
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        # Trainable projection heads
        # Map 768-dim encoder outputs to shared embed_dim
        self.text_proj = nn.Linear(768, embed_dim)
        self.image_proj = nn.Linear(768, embed_dim)

        # Learnable temperature (log scale for stability)
        self.log_temp = nn.Parameter(
            torch.tensor(np.log(1 / 0.07))
        )

    def encode_text(
        self, input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode text to normalized embeddings."""
        with torch.no_grad():
            out = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        # CLS token embedding
        cls = out.last_hidden_state[:, 0, :]
        # Project and L2-normalize
        proj = self.text_proj(cls)
        return F.normalize(proj, dim=-1)

    def encode_image(
        self, pixel_values: torch.Tensor
    ) -> torch.Tensor:
        """Encode images to normalized embeddings."""
        with torch.no_grad():
            out = self.image_encoder(
                pixel_values=pixel_values
            )
        # CLS token embedding
        cls = out.last_hidden_state[:, 0, :]
        # Project and L2-normalize
        proj = self.image_proj(cls)
        return F.normalize(proj, dim=-1)

    def forward(
        self, input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> tuple:
        """
        Compute image and text embeddings, similarity
        matrix, and symmetric InfoNCE loss.
        """
        # Encode both modalities
        text_emb = self.encode_text(
            input_ids, attention_mask
        )
        image_emb = self.encode_image(pixel_values)

        # Temperature-scaled cosine similarity matrix
        # Both embeddings are already L2-normalized,
        # so dot product = cosine similarity
        temp = self.log_temp.exp()
        # logits shape: (N, N) where N = batch size
        logits = (image_emb @ text_emb.T) * temp

        # Symmetric InfoNCE loss
        # Ground truth: diagonal entries are correct pairs
        N = logits.shape[0]
        targets = torch.arange(N, device=logits.device)

        # Image-to-text: each row is a distribution over
        # texts; the correct text is at index i
        loss_i2t = F.cross_entropy(logits, targets)
        # Text-to-image: each column is a distribution
        # over images; the correct image is at index j
        loss_t2i = F.cross_entropy(logits.T, targets)
        # Average both directions
        loss = (loss_i2t + loss_t2i) / 2

        return loss, logits


# =============================================
# Training demonstration with synthetic data
# =============================================

# Tokenizer and image processor
tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)
processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)

# Create 8 synthetic image-text pairs
# In practice, use real image-caption datasets
captions = [
    "a golden retriever playing in the park",
    "a red sports car on a highway",
    "a fluffy white cat sleeping on a sofa",
    "a tall oak tree in autumn",
    "a bowl of fresh strawberries",
    "a snow covered mountain at sunset",
    "a person riding a bicycle on a trail",
    "an airplane flying above the clouds",
]

np.random.seed(42)
images = [
    Image.fromarray(
        np.random.randint(0, 255, (224, 224, 3),
                          dtype=np.uint8)
    )
    for _ in range(len(captions))
]

# Tokenize all captions
text_encoded = tokenizer(
    captions, padding=True, truncation=True,
    max_length=32, return_tensors="pt",
)
input_ids = text_encoded["input_ids"].to(device)
attention_mask = text_encoded["attention_mask"].to(device)

# Process all images
img_inputs = processor(images=images, return_tensors="pt")
pixel_values = img_inputs["pixel_values"].to(device)

# Initialize CLIP model and optimizer
clip_model = CLIPModel(embed_dim=256).to(device)

# Only train projection heads and temperature
trainable_params = list(clip_model.text_proj.parameters())
trainable_params += list(clip_model.image_proj.parameters())
trainable_params += [clip_model.log_temp]

optimizer = torch.optim.Adam(trainable_params, lr=1e-3)

# Training loop
clip_model.train()
for epoch in range(30):
    loss, logits = clip_model(
        input_ids, attention_mask, pixel_values
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        # Check how many pairs the model matches correctly
        preds = logits.argmax(dim=1)
        targets = torch.arange(
            logits.shape[0], device=device
        )
        acc = (preds == targets).float().mean().item()
        temp = clip_model.log_temp.exp().item()
        print(
            f"Epoch {epoch+1:2d} | "
            f"Loss: {loss.item():.4f} | "
            f"Acc: {acc:.0%} | "
            f"Temp: {temp:.2f}"
        )

# Expected output (approximate):
# Epoch  5 | Loss: ... | Acc: ... | Temp: ...
# Epoch 10 | Loss: ... | Acc: ... | Temp: ...
# Epoch 15 | Loss: ... | Acc: ... | Temp: ...
# Epoch 20 | Loss: ... | Acc: ... | Temp: ...
# Epoch 25 | Loss: ... | Acc: ... | Temp: ...
# Epoch 30 | Loss: ... | Acc: 100% | Temp: ...

# =============================================
# Zero-shot classification demonstration
# =============================================

clip_model.eval()

# Define classes as text prompts
class_prompts = [
    "a photo of a dog",
    "a photo of a car",
    "a photo of a cat",
    "a photo of a tree",
    "a photo of food",
]

# Encode class prompts
class_encoded = tokenizer(
    class_prompts, padding=True, truncation=True,
    max_length=32, return_tensors="pt",
)
class_ids = class_encoded["input_ids"].to(device)
class_mask = class_encoded["attention_mask"].to(device)

with torch.no_grad():
    class_emb = clip_model.encode_text(class_ids, class_mask)
    # Encode a test image (using the first image from
    # training as a demo)
    test_pixel = pixel_values[:1]
    test_emb = clip_model.encode_image(test_pixel)

    # Cosine similarities (embeddings already normalized)
    sims = (test_emb @ class_emb.T).squeeze(0)

print("\nZero-shot classification scores:")
for prompt, score in zip(class_prompts, sims):
    print(f"  {prompt:30s} → {score.item():.4f}")

predicted_class = class_prompts[sims.argmax().item()]
print(f"\nPredicted class: {predicted_class}")

# Note: With synthetic random images, the predictions are
# meaningless. With real images, the model would correctly
# match images to their descriptions.


# ======================================================================
# Chapter 15: Computer Vision & Generative AI > 15.9 Practice Problems > Derivation and Implementation Practice > EXERCISE: USAAIO-Style Generative Model Question (45 minutes)
# ======================================================================

def diffusion_training_step(
    images: torch.Tensor,
    noise_net: nn.Module,
    alpha_bar: torch.Tensor,
) -> torch.Tensor:
    """One training step for a DDPM noise prediction network.

    Args:
        images: clean images, shape (B, C, H, W)
        noise_net: network that takes (x_t, t) and predicts noise
        alpha_bar: cumulative product schedule, shape (T,)

    Returns:
        MSE loss between predicted and actual noise
    """
    # Your implementation here
    pass

