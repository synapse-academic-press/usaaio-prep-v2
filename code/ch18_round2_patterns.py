"""Round 2 Problem Patterns

Companion code for USAAIO Prep, Volume 2, edition 1.2.
Source: chapters-vol2/ch18-round2-patterns.md
Each code block is preceded by a comment showing its location in the book.
"""

# ======================================================================
# Chapter 18: Round 2 Problem Patterns > 18.1 Semi-Supervised Learning Under Constraints > 18.1.6 Complete Semi-Supervised Training Pipeline > BUILD IT: Shape Classification With Pseudo-Labeling
# ======================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

torch.manual_seed(0)
np.random.seed(0)

# ---- 1. Synthetic data generator (stands in for the 1000 shape images) ----
def make_shape_image(size: int, shape_id: int) -> np.ndarray:
    """Return a (size, size, 3) RGB image with a random-color shape on white."""
    img = np.ones((size, size, 3), dtype=np.float32)  # white background
    color = np.random.uniform(0.0, 0.9, size=3).astype(np.float32)
    r = np.random.uniform(0.12, 0.35) * size
    cx = np.random.uniform(r + 2, size - r - 2)
    cy = np.random.uniform(r + 2, size - r - 2)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    if shape_id == 0:  # circle
        mask = (xx - cx)**2 + (yy - cy)**2 <= r**2
    elif shape_id == 1:  # triangle (random rotation)
        theta = np.random.uniform(0, 2 * np.pi)
        verts = np.array([[cx + r * np.cos(theta + k * 2 * np.pi / 3),
                           cy + r * np.sin(theta + k * 2 * np.pi / 3)]
                          for k in range(3)])
        mask = _point_in_polygon(xx, yy, verts)
    else:  # rectangle (random rotation)
        theta = np.random.uniform(0, np.pi)
        w, h = r * np.random.uniform(0.6, 1.2), r * np.random.uniform(0.6, 1.2)
        mask = _point_in_rect(xx, yy, cx, cy, w, h, theta)
    for c in range(3):
        img[..., c] = np.where(mask, color[c], img[..., c])
    return img

def _point_in_polygon(xx, yy, verts):
    # Ray-casting for triangle
    n = len(verts)
    inside = np.zeros_like(xx, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        cond = ((yi > yy) != (yj > yy)) & \
               (xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-9) + xi)
        inside ^= cond
        j = i
    return inside

def _point_in_rect(xx, yy, cx, cy, w, h, theta):
    dx = xx - cx
    dy = yy - cy
    xr = dx * np.cos(-theta) - dy * np.sin(-theta)
    yr = dx * np.sin(-theta) + dy * np.cos(-theta)
    return (np.abs(xr) <= w / 2) & (np.abs(yr) <= h / 2)

def generate_dataset(n_labeled: int, n_unlabeled: int, size: int = 64):
    """Return (X_all, y_labeled, labeled_idx). size=64 keeps the demo fast."""
    n_total = n_labeled + n_unlabeled
    labels = np.random.randint(0, 3, size=n_total)
    X = np.stack([make_shape_image(size, labels[i]) for i in range(n_total)])
    labeled_idx = np.arange(n_labeled)
    return X, labels[:n_labeled], labeled_idx, labels  # last is oracle

# ---- 2. Dataset with augmentation ----
class ShapeDataset(Dataset):
    def __init__(self, X, y, augment: bool = False):
        self.X = X  # (N, H, W, 3) float32 in [0, 1]
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = self.X[i].copy()
        if self.augment:
            img = self._augment(img)
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
        return img, int(self.y[i])

    def _augment(self, img):
        # Color jitter on brightness
        img = np.clip(img * np.random.uniform(0.8, 1.2), 0.0, 1.0)
        # Random horizontal-axis rotation by 90/180/270 degrees (shape-preserving)
        k = np.random.randint(0, 4)
        img = np.rot90(img, k=k, axes=(0, 1)).copy()
        return img

# ---- 3. From-scratch CNN (no torchvision.models) ----
class ShapeCNN(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                        # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                        # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                                        # 16 -> 8
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                                # global avg
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ---- 4. Train one epoch ----
def train_epoch(model, loader, optim, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optim.step()
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, truths = [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        truths.append(y.numpy())
    return f1_score(np.concatenate(truths), np.concatenate(preds),
                    average='macro')

# ---- 5. Pseudo-labeling loop ----
def pseudo_label_round(model, X_unlabeled, device, threshold: float = 0.9):
    """Return (pseudo_idx, pseudo_labels) for samples with max softmax > tau."""
    model.eval()
    ds = ShapeDataset(X_unlabeled, np.zeros(len(X_unlabeled), dtype=np.int64))
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs = F.softmax(model(x.to(device)), dim=1).cpu().numpy()
            all_probs.append(probs)
    probs = np.concatenate(all_probs, axis=0)
    conf = probs.max(axis=1)
    labels = probs.argmax(axis=1)
    keep = np.where(conf > threshold)[0]
    return keep, labels[keep]

# ---- 6. Full pipeline with stratified 5-fold CV on the labeled set ----
def run_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X, y_lab, lab_idx, y_oracle = generate_dataset(n_labeled=200,
                                                    n_unlabeled=800,
                                                    size=64)
    X_lab = X[:200]
    X_unl = X[200:]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_scores = []
    for fold, (tr, va) in enumerate(skf.split(X_lab, y_lab)):
        model = ShapeCNN().to(device)
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
        # Supervised warm-up on this fold's train split
        ds_tr = ShapeDataset(X_lab[tr], y_lab[tr], augment=True)
        ds_va = ShapeDataset(X_lab[va], y_lab[va], augment=False)
        for _ in range(15):
            train_epoch(model, DataLoader(ds_tr, batch_size=32,
                                          shuffle=True), optim, device)
        # Pseudo-labeling rounds
        for rnd, tau in enumerate([0.85, 0.90, 0.95]):
            keep, pl = pseudo_label_round(model, X_unl, device, threshold=tau)
            X_comb = np.concatenate([X_lab[tr], X_unl[keep]], axis=0)
            y_comb = np.concatenate([y_lab[tr], pl], axis=0)
            ds_comb = ShapeDataset(X_comb, y_comb, augment=True)
            for _ in range(10):
                train_epoch(model, DataLoader(ds_comb, batch_size=32,
                                              shuffle=True), optim, device)
        va_f1 = evaluate(model, DataLoader(ds_va, batch_size=64), device)
        cv_scores.append(va_f1)
        print(f"Fold {fold}: macro F1 = {va_f1:.3f}")
    print(f"Mean CV F1: {np.mean(cv_scores):.3f} "
          f"± {np.std(cv_scores):.3f}")

# run_pipeline()
# Typical output on synthetic 64x64 shapes:
#   Fold 0: macro F1 ~ 0.85 to 0.93
#   Fold 4: macro F1 ~ 0.85 to 0.93
#   Mean CV F1: ~ 0.88 +/- 0.03


# ======================================================================
# Chapter 18: Round 2 Problem Patterns > 18.2 Latent Mixture Parameter Inference > 18.2.6 Complete Mixture-Regression Pipeline > BUILD IT: Mixture-Regression EM Pipeline
# ======================================================================

import numpy as np
from scipy.optimize import curve_fit, linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(0)

# ---- 1. The four function families ----
def f_exp(x, a0, a1, a2):
    return a0 * np.exp(a1 * x) + a2

def f_log(x, b0, b1):
    return b0 * np.log(x) + b1

def f_trig(x, c0, c1, c2, c3):
    return c0 * np.sin(c1 * x + c2) + c3

def f_lin(x, d0, d1):
    return d0 * x + d1

FUNCS = [f_exp, f_log, f_trig, f_lin]
N_PARAMS = [3, 2, 4, 2]  # 11 total
P0 = [
    [1.0, 0.5, 0.0],          # exp
    [1.0, 0.0],               # log
    [1.0, 1.0, 0.0, 0.0],     # trig
    [1.0, 0.0],               # lin
]

# ---- 2. Synthetic data generator (known 11 parameters per group) ----
def generate_group(true_params, n_per_func: int = 100, noise: float = 0.3):
    """true_params: list of 4 arrays [(a0,a1,a2),(b0,b1),(c0..c3),(d0,d1)]."""
    xs, ys = [], []
    # exp on [-2, 2]
    x = np.random.uniform(-2, 2, n_per_func)
    xs.append(x)
    ys.append(f_exp(x, *true_params[0])
              + noise * np.random.randn(n_per_func))
    # log on [0.1, 5]
    x = np.random.uniform(0.1, 5, n_per_func)
    xs.append(x)
    ys.append(f_log(x, *true_params[1])
              + noise * np.random.randn(n_per_func))
    # trig on [-5, 5]
    x = np.random.uniform(-5, 5, n_per_func)
    xs.append(x)
    ys.append(f_trig(x, *true_params[2])
              + noise * np.random.randn(n_per_func))
    # lin on [-5, 5]
    x = np.random.uniform(-5, 5, n_per_func)
    xs.append(x)
    ys.append(f_lin(x, *true_params[3])
              + noise * np.random.randn(n_per_func))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    order = np.random.permutation(len(x))
    return x[order], y[order]  # shuffled, no known assignment

# ---- 3. Init: standardize, K-means, fit each func per cluster ----
def initialize(x, y):
    xy = np.stack([x, y], axis=1)
    scaler = StandardScaler().fit(xy)
    xy_s = scaler.transform(xy)
    km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(xy_s)
    cluster = km.labels_
    # Fit each function type to each cluster, record residual RMSE
    cost = np.full((4, 4), np.inf)  # cost[cluster, func_type]
    best_params = [[None] * 4 for _ in range(4)]
    for c in range(4):
        m = cluster == c
        if m.sum() < 5:
            continue
        xc, yc = x[m], y[m]
        for f_id, (fn, p0) in enumerate(zip(FUNCS, P0)):
            # log only accepts x > 0
            if f_id == 1:
                pos = xc > 1e-3
                if pos.sum() < 5:
                    continue
                xc_, yc_ = xc[pos], yc[pos]
            else:
                xc_, yc_ = xc, yc
            try:
                popt, _ = curve_fit(fn, xc_, yc_, p0=p0, maxfev=2000)
                resid = yc_ - fn(xc_, *popt)
                cost[c, f_id] = np.sqrt(np.mean(resid ** 2))
                best_params[c][f_id] = popt
            except (RuntimeError, ValueError):
                continue
    # Hungarian algorithm: assign each cluster to a distinct function type
    row, col = linear_sum_assignment(cost)
    # col[i] is the function type assigned to cluster row[i]
    init_theta = [None] * 4  # index by function type
    for c_idx, f_idx in zip(row, col):
        init_theta[f_idx] = best_params[c_idx][f_idx] \
                            if best_params[c_idx][f_idx] is not None \
                            else np.asarray(P0[f_idx])
    return init_theta

# ---- 4. E-step: compute responsibilities ----
def e_step(x, y, theta, sigma: float = 0.5):
    N = len(x)
    log_probs = np.full((N, 4), -np.inf)
    for k, fn in enumerate(FUNCS):
        if theta[k] is None:
            continue
        try:
            mu = fn(x, *theta[k])
        except (FloatingPointError, ValueError):
            continue
        # Log Gaussian (constants drop out of responsibilities)
        log_probs[:, k] = -0.5 * ((y - mu) / sigma) ** 2
    # Log-domain normalization
    m = log_probs.max(axis=1, keepdims=True)
    probs = np.exp(log_probs - m)
    probs /= probs.sum(axis=1, keepdims=True) + 1e-12
    return probs  # shape (N, 4)

# ---- 5. M-step: weighted curve_fit for each function type ----
def m_step(x, y, gamma, prev_theta):
    new_theta = []
    for k, (fn, p0) in enumerate(zip(FUNCS, P0)):
        w = gamma[:, k]
        if w.sum() < 3:
            new_theta.append(prev_theta[k])
            continue
        # log only defined for x > 0
        if k == 1:
            mask = x > 1e-3
            x_k, y_k, w_k = x[mask], y[mask], w[mask]
        else:
            x_k, y_k, w_k = x, y, w
        # curve_fit uses sigma^2 proportional to inverse weight
        sigma_eff = 1.0 / np.sqrt(w_k + 1e-6)
        try:
            p0_k = (prev_theta[k]
                    if prev_theta[k] is not None else p0)
            popt, _ = curve_fit(
                fn, x_k, y_k, p0=p0_k,
                sigma=sigma_eff, absolute_sigma=False,
                maxfev=5000,
            )
            new_theta.append(popt)
        except (RuntimeError, ValueError):
            fallback = (prev_theta[k]
                        if prev_theta[k] is not None
                        else np.asarray(p0))
            new_theta.append(fallback)
    return new_theta

# ---- 6. Log-likelihood monitor ----
def log_likelihood(x, y, theta, sigma: float = 0.5):
    N = len(x)
    log_px = np.full((N, 4), -np.inf)
    for k, fn in enumerate(FUNCS):
        if theta[k] is None:
            continue
        try:
            mu = fn(x, *theta[k])
        except (FloatingPointError, ValueError):
            continue
        log_px[:, k] = (-0.5 * ((y - mu) / sigma) ** 2
                        - np.log(sigma * np.sqrt(2 * np.pi)))
    log_pi = np.log(0.25)  # uniform mixture weight
    m = (log_pi + log_px).max(axis=1, keepdims=True)
    lse = m.squeeze() + np.log(np.exp(log_pi + log_px - m).sum(axis=1))
    return lse.sum()

# ---- 7. Full per-group EM ----
def fit_one_group(x, y, max_iter: int = 50, tol: float = 1e-4):
    theta = initialize(x, y)
    prev_ll = -np.inf
    for it in range(max_iter):
        gamma = e_step(x, y, theta)
        theta = m_step(x, y, gamma, theta)
        ll = log_likelihood(x, y, theta)
        if ll - prev_ll < tol and it > 3:
            break
        prev_ll = ll
    # Flatten to 11 parameters in order a0,a1,a2,b0,b1,c0,c1,c2,c3,d0,d1
    params11 = np.concatenate([theta[k] for k in range(4)])
    return params11, ll

# ---- 8. RMSE scoring across many groups ----
def score_groups(n_groups: int = 20):
    rmses = []
    for g in range(n_groups):
        true = [
            np.array([np.random.uniform(0.5, 2.0),
                      np.random.uniform(0.2, 0.8),
                      np.random.uniform(-1, 1)]),                # exp
            np.array([np.random.uniform(0.5, 2.0),
                      np.random.uniform(-1, 1)]),                # log
            np.array([np.random.uniform(0.5, 2.0),
                      np.random.uniform(0.5, 1.5),
                      np.random.uniform(0, np.pi),
                      np.random.uniform(-1, 1)]),                # trig
            np.array([np.random.uniform(-1, 1),
                      np.random.uniform(-1, 1)]),                # lin
        ]
        x, y = generate_group(true)
        pred11, _ = fit_one_group(x, y)
        true11 = np.concatenate(true)
        rmses.append(np.sqrt(np.mean((pred11 - true11) ** 2)))
    rmses = np.asarray(rmses)
    print(f"Per-group RMSE: mean {rmses.mean():.3f}, median {np.median(rmses):.3f}")
    return rmses

# rmses = score_groups(20)
# Typical output (varies with seed and noise level):
#   Per-group RMSE: mean ~ 0.4 to 0.9, median ~ 0.3 to 0.6

