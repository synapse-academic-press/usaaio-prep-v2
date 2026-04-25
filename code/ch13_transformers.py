"""Attention and Transformers

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch13-transformers.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 13: Transformers & Attention > 13.2 The Attention Mechanism > Scaled Dot-Product Attention > BUILD IT: Scaled Dot-Product Attention from Scratch
# ======================================================================

import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention.

    Args:
        Q: queries, shape (batch, seq_len, d_k)
        K: keys,    shape (batch, seq_len, d_k)
        V: values,  shape (batch, seq_len, d_v)
        mask: optional boolean mask, shape (batch, seq_len, seq_len)
              True = position to MASK (set to -inf before softmax)

    Returns:
        output: weighted values, shape (batch, seq_len, d_v)
        weights: attention weights, shape (batch, seq_len, seq_len)
    """
    d_k = Q.size(-1)

    # Step 1: raw scores — (batch, seq_len, seq_len)
    scores = Q @ K.transpose(-2, -1)

    # Step 2: scale by sqrt(d_k) to stabilize gradients
    scores = scores / (d_k ** 0.5)

    # Step 3 (optional): apply mask for causal or padding attention
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # Step 4: softmax over the key dimension (last axis)
    weights = F.softmax(scores, dim=-1)

    # Step 5: weighted sum of values
    output = weights @ V

    return output, weights


# --- Demo: 4 tokens, d_k = 3 ---
torch.manual_seed(42)
batch_size, seq_len, d_k = 1, 4, 3

Q = torch.randn(batch_size, seq_len, d_k, device=device)
K = torch.randn(batch_size, seq_len, d_k, device=device)
V = torch.randn(batch_size, seq_len, d_k, device=device)

output, weights = scaled_dot_product_attention(Q, K, V)

print("Attention weights (row = query, col = key):")
print(weights[0].detach().cpu())
# Each row sums to 1 — verify:
print("Row sums:", weights[0].sum(dim=-1).detach().cpu())
print("Output shape:", output.shape)


# ======================================================================
# Chapter 13: Transformers & Attention > 13.3 Multi-Head Attention > SEE IT: Multi-Head Attention > BUILD IT: Multi-Head Attention in PyTorch
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiHeadAttention(nn.Module):
    """Multi-head attention from scratch — no nn.MultiheadAttention."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimension per head

        # Combined projections for all heads
        self.W_Q = nn.Linear(d_model, d_model)  # projects to h * d_k = d_model
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)  # output projection

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention: queries, keys, values all come from X.

        Args:
            X: input, shape (batch, seq_len, d_model)
            mask: optional mask, shape (batch, 1, seq_len, seq_len)

        Returns:
            output, shape (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = X.shape

        # Step 1: project to Q, K, V — each is (batch, seq_len, d_model)
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        # Step 2: reshape to (batch, num_heads, seq_len, d_k)
        # Split d_model into num_heads chunks of size d_k
        Q = Q.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)
        K = K.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)
        V = V.view(
            batch_size, seq_len,
            self.num_heads, self.d_k
        ).transpose(1, 2)

        # Step 3: scaled dot-product attention per head
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # (batch, heads, seq, seq)
        weights = F.softmax(scores, dim=-1)
        # (batch, heads, seq, d_k)
        context = weights @ V

        # Step 4: concatenate heads — reverse the split
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, self.d_model)

        # Step 5: output projection
        return self.W_O(context)


# --- Demo ---
torch.manual_seed(42)
batch_size, seq_len, d_model, num_heads = 2, 8, 64, 4

mha = MultiHeadAttention(d_model, num_heads).to(device)
X = torch.randn(batch_size, seq_len, d_model, device=device)
out = mha(X)
print("Input shape: ", X.shape)
print("Output shape:", out.shape)

# Count parameters
total_params = sum(p.numel() for p in mha.parameters())
print(f"Parameters: {total_params}")
# Expected: 4 * 64 * 64 + 4 * 64 = 16640 (weights + biases)


# ======================================================================
# Chapter 13: Transformers & Attention > 13.5 Linear Attention with Relative Positional Encoding > 13.5.3 PyTorch Implementation (Round 2 Part 1.3) > BUILD IT: Plot ELU and $\phi(x) = 1 + \text{ELU}(x)$ (Part 1.3.2, 5 pts)
# ======================================================================

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# x values on [-3, 3]
x = torch.linspace(-3.0, 3.0, steps=200)

# ELU from nn.ELU (default alpha=1.0)
elu = nn.ELU()
y_elu = elu(x)            # ELU(x) = x if x >= 0 else e^x - 1
y_phi = 1.0 + y_elu       # phi(x) = 1 + ELU(x), always > 0

# Figure 1: ELU alone
plt.figure(figsize=(5, 4))
plt.plot(x.numpy(), y_elu.numpy(), linewidth=2)
plt.axhline(0.0, color="gray", linewidth=0.5)
plt.axvline(0.0, color="gray", linewidth=0.5)
plt.title(r"$\mathrm{ELU}(x)$")
plt.xlabel("x")
plt.ylabel("ELU(x)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("elu.png", dpi=150)
plt.show()

# Figure 2: phi(x) = 1 + ELU(x)
plt.figure(figsize=(5, 4))
plt.plot(x.numpy(), y_phi.numpy(), linewidth=2)
plt.axhline(0.0, color="gray", linewidth=0.5)
plt.axvline(0.0, color="gray", linewidth=0.5)
plt.title(r"$\phi(x) = 1 + \mathrm{ELU}(x)$")
plt.xlabel("x")
plt.ylabel(r"$\phi(x)$")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("phi.png", dpi=150)
plt.show()

# Sanity checks:
# ELU(-3) = e^(-3) - 1 ≈ -0.9502;  phi(-3) ≈ 0.0498 > 0 ✓
# ELU(0) = 0;                       phi(0) = 1
# ELU(3) = 3;                       phi(3) = 4


# ======================================================================
# Chapter 13: Transformers & Attention > 13.5 Linear Attention with Relative Positional Encoding > 13.5.3 PyTorch Implementation (Round 2 Part 1.3) > BUILD IT: `MyLinearAttentionRelativePos` From Scratch (Part 1.3.3, 10 pts)
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class MyLinearAttentionRelativePos(nn.Module):
    """Multi-head linear self-attention with additive relative positional encoding.

    Uses feature map phi(x) = 1 + ELU(x). Score for a (query i, key j) pair is
    proportional to phi(q_i)^T phi(k_j + r_{j-i}). Because r_{j-i} depends on the
    query index, we cannot fully precompute key sums in a query-independent way;
    we contract over keys per query, which is an O(T^2 d) inner loop vectorized
    with einsum. For T <= a few thousand this is fast on an L4 GPU.

    Args:
        d_model: token embedding length.
        num_heads: H, must divide d_model.
        seq_len: T, the sequence length (same for all samples).

    Shapes (forward):
        x:      (B, T, d_model)
        output: (B, T, d_model)
    """

    def __init__(self, d_model: int, num_heads: int, seq_len: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "num_heads must divide d_model"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d = d_model // num_heads          # per-head dim
        self.T = seq_len

        # Q, K, V, O projections — no bias, to match Part 1.3.1 param count
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        # Relative positional table, one per head.
        # Offsets range from -(T-1) to +(T-1), giving 2T-1 entries.
        # Variance-preserving init: Var(r) = Var(k). Linear layers default to
        # Kaiming-uniform with per-component variance ~ 1 / d_model. We mirror
        # that by initializing r with std ~ 1 / sqrt(d_model).
        self.R = nn.Parameter(
            torch.randn(num_heads, 2 * seq_len - 1, self.d) / (d_model ** 0.5)
        )

        self.elu = nn.ELU()

    def phi(self, z: torch.Tensor) -> torch.Tensor:
        """Feature map phi(x) = 1 + ELU(x). Guarantees phi(x) > 0."""
        return 1.0 + self.elu(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Linear attention with relative positional encoding.

        Args:
            x: (B, T, d_model) input sequence.
        Returns:
            (B, T, d_model) output sequence.
        """
        B, T, _ = x.shape
        assert T == self.T, f"seq_len mismatch: got {T}, module configured for {self.T}"
        H, d = self.num_heads, self.d

        # Project and reshape to (B, H, T, d)
        Q = self.W_Q(x).view(B, T, H, d).transpose(1, 2)
        K = self.W_K(x).view(B, T, H, d).transpose(1, 2)
        V = self.W_V(x).view(B, T, H, d).transpose(1, 2)

        # Shifted keys K[b,h,i,j,:] = K[b,h,j,:] + R[h, j-i+(T-1), :].
        # R has shape (H, 2T-1, d). Build an index tensor of shape
        # (T, T) where entry (i, j) = j - i + (T - 1) in [0, 2T-2].
        idx = torch.arange(T, device=x.device)
        offset = idx.unsqueeze(0) - idx.unsqueeze(1) + (T - 1)  # (T, T), int
        # Gather relative vectors: R_ij shape (H, T, T, d)
        R_ij = self.R[:, offset, :]                              # (H, T, T, d)

        # Broadcast K to pair with each query position i
        # K: (B, H, T, d)  →  (B, H, 1, T, d) to broadcast across queries
        # R_ij: (H, T, T, d)  →  (1, H, T, T, d) to broadcast across batch
        # K_shift shape: (B, H, T, T, d)
        K_shift = K.unsqueeze(2) + R_ij.unsqueeze(0)

        # Apply feature map
        phi_Q = self.phi(Q)         # (B, H, T, d)
        phi_K = self.phi(K_shift)   # (B, H, T, T, d)

        # Numerator: sum_j phi(K_shift[i, j])^T phi(Q[i]) * v_j
        # First compute scalar score s[b,h,i,j] = phi_Q[b,h,i,:] · phi_K[b,h,i,j,:]
        scores = torch.einsum("bhid,bhijd->bhij", phi_Q, phi_K)  # (B, H, T, T)

        # Output numerator: weighted sum over j
        num = torch.einsum("bhij,bhjd->bhid", scores, V)         # (B, H, T, d)

        # Denominator: sum_j scores[b,h,i,j]
        den = scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)   # (B, H, T, 1)

        out = num / den                                          # (B, H, T, d)

        # Concatenate heads: (B, H, T, d) → (B, T, H, d) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.W_O(out)


# --- Smoke test on CPU (Colab's default) ---
if __name__ == "__main__":
    torch.manual_seed(0)
    d_model, H, T = 32, 4, 16   # small T for CPU sanity check
    attn = MyLinearAttentionRelativePos(d_model, H, T)
    x = torch.randn(2, T, d_model)
    y = attn(x)
    print("input :", x.shape)   # (2, 16, 32)
    print("output:", y.shape)   # (2, 16, 32)

    # Parameter count matches Part 1.3.1: 4*d_model^2 + (2T-1)*d_model
    expected = 4 * d_model ** 2 + (2 * T - 1) * d_model
    actual = sum(p.numel() for p in attn.parameters())
    print(f"params: expected {expected}, got {actual}")
    # expected 4*1024 + 31*32 = 4096 + 992 = 5088


# ======================================================================
# Chapter 13: Transformers & Attention > 13.5 Linear Attention with Relative Positional Encoding > 13.5.4 Encoder-Only Transformer for FordA (Round 2 Part 1.4) > BUILD IT: FordA Encoder-Only Transformer
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class FordATransformerEncoderBlock(nn.Module):
    """Encoder block: pre-LN → linear attn → residual → pre-LN → FFN → residual."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        seq_len: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MyLinearAttentionRelativePos(d_model, num_heads, seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class FordAClassifier(nn.Module):
    """Encoder-only transformer for FordA binary classification."""

    def __init__(
        self,
        seq_len: int = 500,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(1, d_model)   # per-timestep embedding of scalar
        self.blocks = nn.ModuleList([
            FordATransformerEncoderBlock(
                d_model, num_heads, seq_len, d_ff, dropout
            )
            for _ in range(num_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) scalar time series → (B, T, 1) → (B, T, d_model)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        h = self.ln_out(h)
        h = h.mean(dim=1)      # global average pool over time
        return self.head(h)


# --- Training loop template (runs on L4 GPU) ---
def train_forda(model, train_loader, val_loader, epochs: int = 40) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Validation macro F1
        model.eval()
        all_pred, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                pred = model(xb).argmax(dim=-1).cpu()
                all_pred.append(pred)
                all_true.append(yb)
        y_pred = torch.cat(all_pred).numpy()
        y_true = torch.cat(all_true).numpy()
        # macro F1 computation (no sklearn — implement inline if banned)
        f1_per_class = []
        for c in (0, 1):
            tp = ((y_pred == c) & (y_true == c)).sum()
            fp = ((y_pred == c) & (y_true != c)).sum()
            fn = ((y_pred != c) & (y_true == c)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            f1_per_class.append(f1)
        macro_f1 = sum(f1_per_class) / 2
        print(f"epoch {epoch:2d}  macro-F1 = {macro_f1:.4f}")


# --- Instantiation ---
# model = FordAClassifier(seq_len=500, d_model=32, num_heads=4, num_layers=2)
# train_forda(model, train_loader, val_loader, epochs=40)
#
# Expected validation macro-F1 around 0.85-0.92 after 30-40 epochs,
# depending on seed and hyperparameter tuning. Random guessing = 0.5.


# ======================================================================
# Chapter 13: Transformers & Attention > 13.6 The Full Transformer Architecture > Layer Normalization > BUILD IT: Transformer Encoder Block
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention (same as Section 13.3)."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, _ = X.shape
        Q = self.W_Q(X).view(
            B, S, self.num_heads, self.d_k
        ).transpose(1, 2)
        K = self.W_K(X).view(
            B, S, self.num_heads, self.d_k
        ).transpose(1, 2)
        V = self.W_V(X).view(
            B, S, self.num_heads, self.d_k
        ).transpose(1, 2)

        scores = (
            Q @ K.transpose(-2, -1)
            / (self.d_k ** 0.5)
        )
        if mask is not None:
            scores = scores.masked_fill(
                mask, float("-inf")
            )
        weights = F.softmax(scores, dim=-1)
        context = (weights @ V).transpose(
            1, 2
        ).contiguous().view(B, S, self.d_model)
        return self.W_O(context)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expand → GELU → contract (GELU is standard in modern transformers)
        return self.linear2(F.gelu(self.linear1(x)))


class TransformerEncoderBlock(nn.Module):
    """One encoder block: self-attention + FFN, each with
    residual connection and layer normalization (pre-norm)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor,
        mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Pre-norm: normalize before sub-layer, add residual after
        # Sub-layer 1: multi-head self-attention
        normed = self.norm1(x)
        x = x + self.dropout(self.attn(normed, mask))

        # Sub-layer 2: feed-forward network
        normed = self.norm2(x)
        x = x + self.dropout(self.ffn(normed))

        return x


class TransformerEncoder(nn.Module):
    """Stack of N encoder blocks with positional encoding."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # Learned positional embedding
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)  # final layer norm
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, seq_len) integer token IDs

        Returns:
            (batch, seq_len, d_model) contextualized representations
        """
        B, S = token_ids.shape
        positions = torch.arange(S, device=token_ids.device).unsqueeze(0)

        # Combine token embeddings + positional embeddings
        x = self.token_emb(token_ids) + self.pos_emb(positions)
        x = self.dropout(x)

        # Pass through each encoder block
        for layer in self.layers:
            x = layer(x)

        return self.norm(x)


# --- Demo: small transformer encoder ---
torch.manual_seed(42)
vocab_size = 1000
d_model = 64
num_heads = 4
d_ff = 256
num_layers = 3
max_seq_len = 32

encoder = TransformerEncoder(
    vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len
).to(device)

# Fake input: batch of 2 sequences, each 10 tokens
token_ids = torch.randint(0, vocab_size, (2, 10), device=device)
output = encoder(token_ids)
print("Input shape: ", token_ids.shape)
print("Output shape:", output.shape)

total_params = sum(p.numel() for p in encoder.parameters())
print(f"Total parameters: {total_params:,}")


# ======================================================================
# Chapter 13: Transformers & Attention > 13.10 Graph Neural Networks: Attention Beyond Sequences > From GCN to Graph Attention: GAT > BUILD IT: Two-Layer GCN in Pure PyTorch
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GCNLayer(nn.Module):
    """Single Graph Convolutional Network layer.

    Computes: H' = sigma(D^{-1} A X W)
    where A includes self-loops.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        # Learnable weight matrix W: (in_features, out_features)
        self.W = nn.Linear(in_features, out_features, bias=False)

    def forward(
        self, X: torch.Tensor, A_norm: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            X: node features, shape (num_nodes, in_features)
            A_norm: normalized adjacency D^{-1}(A + I),
                    shape (num_nodes, num_nodes)

        Returns:
            Updated features, shape (num_nodes, out_features)
        """
        # Step 1: aggregate neighbor features via normalized adjacency
        # A_norm @ X averages each node's neighborhood (including self)
        neighbor_agg = A_norm @ X  # (num_nodes, in_features)

        # Step 2: linear projection to new feature dimension
        out = self.W(neighbor_agg)  # (num_nodes, out_features)

        return out


class GCN(nn.Module):
    """Two-layer GCN for node classification."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.layer1 = GCNLayer(in_features, hidden_dim)
        self.layer2 = GCNLayer(hidden_dim, num_classes)

    def forward(
        self, X: torch.Tensor, A_norm: torch.Tensor
    ) -> torch.Tensor:
        """Two-layer forward pass with ReLU after layer 1.

        Args:
            X: node features, shape (num_nodes, in_features)
            A_norm: normalized adjacency, shape (num_nodes, num_nodes)

        Returns:
            Log-probabilities, shape (num_nodes, num_classes)
        """
        # Layer 1: aggregate + project + ReLU
        H = F.relu(self.layer1(X, A_norm))

        # Layer 2: aggregate + project (no activation — raw logits)
        H = self.layer2(H, A_norm)

        # Log-softmax for classification loss
        return F.log_softmax(H, dim=1)


def normalize_adjacency(A: torch.Tensor) -> torch.Tensor:
    """Compute D^{-1}(A + I) — row-normalized adjacency with self-loops.

    Args:
        A: adjacency matrix, shape (n, n)

    Returns:
        Normalized adjacency, shape (n, n)
    """
    # Add self-loops: every node connects to itself
    A_hat = A + torch.eye(A.size(0), device=A.device)

    # Degree matrix: sum of each row
    D = A_hat.sum(dim=1)  # (n,)

    # D^{-1}: inverse degree (avoid division by zero)
    D_inv = 1.0 / D
    D_inv[D == 0] = 0.0

    # Row-normalize: D^{-1} @ A_hat
    # Efficient: multiply each row by its inverse degree
    A_norm = D_inv.unsqueeze(1) * A_hat

    return A_norm


# --- Demo: Small graph with node classification ---

# Define a small graph: 8 nodes, 2 classes
# This is a simplified "club" graph with two communities
edges = [
    (0, 1), (0, 2), (0, 3),  # Node 0 connects to 1, 2, 3
    (1, 2), (1, 3),           # Node 1 connects to 2, 3
    (2, 3),                   # Dense cluster: nodes 0-3
    (4, 5), (4, 6), (4, 7),  # Node 4 connects to 5, 6, 7
    (5, 6), (5, 7),           # Node 5 connects to 6, 7
    (6, 7),                   # Dense cluster: nodes 4-7
    (3, 4),                   # Single bridge between communities
]

num_nodes = 8
A = torch.zeros(num_nodes, num_nodes, device=device)
for i, j in edges:
    A[i, j] = 1.0
    A[j, i] = 1.0  # Undirected graph: symmetric adjacency

# Node features: 4-dimensional random features
torch.manual_seed(42)
X = torch.randn(num_nodes, 4, device=device)

# Labels: nodes 0-3 belong to class 0, nodes 4-7 to class 1
labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device)

# Precompute normalized adjacency (constant for this graph)
A_norm = normalize_adjacency(A)

print("Adjacency matrix (with self-loops):")
print((A + torch.eye(num_nodes, device=device)).int())
print("\nNormalized adjacency (each row sums to 1):")
print(A_norm.round(decimals=3))

# Build model: 4 input features → 8 hidden → 2 classes
model = GCN(in_features=4, hidden_dim=8, num_classes=2).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Train using ALL nodes as labeled (in practice you would
# mask some for train/val/test — this demo shows the GCN forward pass)
model.train()
for epoch in range(200):
    optimizer.zero_grad()
    out = model(X, A_norm)  # (8, 2) log-probabilities
    loss = F.nll_loss(out, labels)
    loss.backward()
    optimizer.step()

# Evaluate
model.eval()
with torch.no_grad():
    out = model(X, A_norm)
    preds = out.argmax(dim=1)
    accuracy = (preds == labels).float().mean().item()

print(f"\nAfter 200 epochs:")
print(f"Predictions: {preds.tolist()}")
print(f"True labels: {labels.tolist()}")
print(f"Accuracy:    {accuracy:.0%}")
# Expected: 100% accuracy on this small separable graph

# Count parameters
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total}")
# Layer 1: 4*8 = 32, Layer 2: 8*2 = 16 → Total: 48


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes)
# ======================================================================

import torch
import torch.nn.functional as F

Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
K = torch.tensor([[1., 1.], [0., 1.], [1., 0.]])
V = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

scores = Q @ K.T / (2 ** 0.5)
weights = F.softmax(scores, dim=-1)
output = weights @ V

print("Scores:\n", scores)
print("Weights:\n", weights)
print("Output:\n", output)


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes) > EXERCISE: Implement a Causal Mask (20 minutes)
# ======================================================================

import torch
import torch.nn.functional as F


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Create an upper-triangular causal mask.

    Returns:
        Boolean mask of shape (seq_len, seq_len).
        True at positions that should be MASKED (future tokens).
    """
    # torch.triu with diagonal=1 gives the strict upper triangle
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask.bool()


# Test it
mask = create_causal_mask(4, torch.device("cpu"))
print("Causal mask (True = blocked):")
print(mask.int())
# Expected:
# [[0, 1, 1, 1],
#  [0, 0, 1, 1],
#  [0, 0, 0, 1],
#  [0, 0, 0, 0]]

# Use with attention
Q = torch.randn(1, 4, 3)
K = torch.randn(1, 4, 3)
V = torch.randn(1, 4, 3)

scores = Q @ K.transpose(-2, -1) / (3 ** 0.5)
scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
weights = F.softmax(scores, dim=-1)
print("\nAttention weights with causal mask:")
print(weights[0])
# Each row i should have zero weight for columns > i


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes) > EXERCISE: Progressive Attention — Hand Computation (5 pts, 10 minutes)
# ======================================================================

import torch
import torch.nn.functional as F

Q = torch.tensor([[2., 0.], [0., 1.], [1., 1.]])
K = torch.tensor([[1., 0.], [0., 2.], [1., 1.]])
V = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

scores = Q @ K.T / (2 ** 0.5)
weights = F.softmax(scores, dim=-1)
output = weights @ V

print("Scaled scores:\n", scores.round(decimals=3))
print("Weights:\n", weights.round(decimals=3))
print("Output:\n", output.round(decimals=3))


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes) > EXERCISE: Progressive Attention — Single-Head Attention Function (5 pts, 15 minutes)
# ======================================================================

import torch
import torch.nn.functional as F


def single_head_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention (single head).

    Args:
        Q: queries, shape (batch, seq_len, d_k)
        K: keys,    shape (batch, seq_len, d_k)
        V: values,  shape (batch, seq_len, d_v)
        mask: boolean mask, shape (batch, seq_len, seq_len)
              True at positions to block (set to -inf)

    Returns:
        output:  shape (batch, seq_len, d_v)
        weights: shape (batch, seq_len, seq_len)
    """
    d_k = Q.size(-1)

    # Compute raw scores: (batch, seq_len, seq_len)
    scores = Q @ K.transpose(-2, -1)

    # Scale by sqrt(d_k) to prevent softmax saturation
    scores = scores / (d_k ** 0.5)

    # Apply mask: blocked positions get -inf before softmax
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # Softmax over key dimension
    weights = F.softmax(scores, dim=-1)

    # Weighted sum of values
    output = weights @ V

    return output, weights


# --- Verify ---
torch.manual_seed(0)
B, N, D = 2, 4, 8
Q = torch.randn(B, N, D)
K = torch.randn(B, N, D)
V = torch.randn(B, N, D)

out, w = single_head_attention(Q, K, V)
print(f"Output shape: {out.shape}")   # (2, 4, 8)
print(f"Weights shape: {w.shape}")    # (2, 4, 4)
print(f"Row sums: {w.sum(dim=-1)}")   # All ~1.0

# Test with causal mask
mask = torch.triu(torch.ones(N, N), diagonal=1).bool()
mask = mask.unsqueeze(0).expand(B, -1, -1)
out_masked, w_masked = single_head_attention(Q, K, V, mask)
print(f"Causal weights row 0: {w_masked[0, 0]}")
# Only first position should have nonzero weight


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes) > EXERCISE: Progressive Attention — Multi-Head Attention Class (10 pts, 25 minutes)
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention from scratch."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0, \
            "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Combined projections: one big matrix per Q, K, V
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention forward pass.

        Args:
            X: input, shape (batch, seq_len, d_model)
            mask: optional, shape (batch, 1, seq_len, seq_len)

        Returns:
            output, shape (batch, seq_len, d_model)
        """
        B, N, _ = X.shape

        # Project to Q, K, V — each (batch, seq_len, d_model)
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        # Reshape: (batch, seq_len, d_model)
        #       → (batch, seq_len, num_heads, d_k)
        #       → (batch, num_heads, seq_len, d_k)
        Q = Q.view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention per head
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        context = weights @ V  # (batch, heads, seq_len, d_k)

        # Concatenate heads: transpose back and reshape
        context = context.transpose(1, 2).contiguous()
        context = context.view(B, N, self.d_model)

        # Output projection
        return self.W_O(context)


# --- Verify ---
torch.manual_seed(42)
d_model, num_heads = 64, 8
mha = MultiHeadAttention(d_model, num_heads)

X = torch.randn(2, 10, d_model)
out = mha(X)
print(f"Input shape:  {X.shape}")    # (2, 10, 64)
print(f"Output shape: {out.shape}")  # (2, 10, 64)

params = sum(p.numel() for p in mha.parameters())
print(f"Parameters: {params}")
# 4 * 64 * 64 + 4 * 64 = 16640 (weights + biases)


# ======================================================================
# Chapter 13: Transformers & Attention > 13.11 Putting It All Together: Attention Computation by Hand > EXERCISE: Compute Attention by Hand (30 minutes) > EXERCISE: Progressive Attention — Cross-Attention (10 pts, 25 minutes)
# ======================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    """Multi-head cross-attention: Q from decoder, K/V from encoder."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Q comes from decoder, K and V come from encoder
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(
        self,
        X_dec: torch.Tensor,
        X_enc: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention forward pass.

        Args:
            X_dec: decoder input, shape (batch, dec_len, d_model)
            X_enc: encoder output, shape (batch, enc_len, d_model)
            mask: optional, shape (batch, 1, dec_len, enc_len)

        Returns:
            output, shape (batch, dec_len, d_model)
        """
        B = X_dec.size(0)
        dec_len = X_dec.size(1)
        enc_len = X_enc.size(1)

        # Queries from decoder, keys/values from encoder
        Q = self.W_Q(X_dec)  # (batch, dec_len, d_model)
        K = self.W_K(X_enc)  # (batch, enc_len, d_model)
        V = self.W_V(X_enc)  # (batch, enc_len, d_model)

        # Split into heads
        Q = Q.view(B, dec_len, self.num_heads, self.d_k)
        Q = Q.transpose(1, 2)  # (batch, heads, dec_len, d_k)

        K = K.view(B, enc_len, self.num_heads, self.d_k)
        K = K.transpose(1, 2)  # (batch, heads, enc_len, d_k)

        V = V.view(B, enc_len, self.num_heads, self.d_k)
        V = V.transpose(1, 2)  # (batch, heads, enc_len, d_k)

        # Attention: scores shape is (batch, heads, dec_len, enc_len)
        # This is NOT square when dec_len != enc_len
        scores = Q @ K.transpose(-2, -1) / (self.d_k ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        # Softmax over encoder positions (keys)
        weights = F.softmax(scores, dim=-1)

        # Weighted sum of encoder values
        context = weights @ V  # (batch, heads, dec_len, d_k)

        # Concatenate heads
        context = context.transpose(1, 2).contiguous()
        context = context.view(B, dec_len, self.d_model)

        return self.W_O(context)


# --- Verify: decoder attends to encoder ---
torch.manual_seed(42)
d_model, num_heads = 64, 8

cross_attn = CrossAttention(d_model, num_heads)

# Encoder output: 2 batches, 20 tokens
X_enc = torch.randn(2, 20, d_model)

# Decoder input: 2 batches, 5 tokens (shorter sequence)
X_dec = torch.randn(2, 5, d_model)

out = cross_attn(X_dec, X_enc)
print(f"Encoder shape: {X_enc.shape}")  # (2, 20, 64)
print(f"Decoder shape: {X_dec.shape}")  # (2, 5, 64)
print(f"Output shape:  {out.shape}")    # (2, 5, 64)

# Attention weight matrix is (2, 8, 5, 20) — NOT square
# Each decoder token attends to all 20 encoder tokens
# This is how the decoder "reads" the encoder representation

params = sum(p.numel() for p in cross_attn.parameters())
print(f"Parameters: {params}")
# Same as self-attention: 4 * 64 * 64 + 4 * 64 = 16640
# Cross-attention has the same parameter count as self-attention;
# the only difference is the SOURCE of Q vs K, V

