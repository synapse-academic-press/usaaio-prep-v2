# USAAIO Prep — Companion Code

**Volume 2: Deep Learning & Advanced AI** (Edition 1.2, April 2026)

Published by [Synapse Academic Press](https://github.com/synapse-academic-press)

---

## About

This repository contains the companion code for *USAAIO Prep: Visual-First Guide to the USA AI Olympiad, Volume 2*. Every BUILD IT block, exercise, and drill from the book is collected here as a standalone Python file — one per chapter.

All code is calibrated to **Google Colab** with the L4 GPU runtime (the runtime USAAIO Round 2 explicitly requires for Problem 1). Most code also runs on T4 GPU and CPU; chapters that require the L4 budget are noted in the file header.

The code in this repository is kept in sync with the latest book edition. See [`ERRATA.md`](ERRATA.md) for a full list of corrections applied between editions.

## Code Files

| File | Chapter | Description |
|------|---------|-------------|
| `code/ch10_pytorch.py` | Ch 10: PyTorch Fundamentals | Tensors, autograd, `nn.Module`, training loops, MNIST classifier; Fill-It / Fix-It drills |
| `code/ch11_neural_networks.py` | Ch 11: Neural Networks | Backpropagation derivation + numerical check, BatchNorm, Xavier and He initialization |
| `code/ch12_cnns.py` | Ch 12: CNNs | Conv2d arithmetic, padding/stride, CIFAR-10 architecture, transfer learning, inverse problems |
| `code/ch13_transformers.py` | Ch 13: Attention and Transformers | Scaled dot-product attention from scratch, multi-head, sinusoidal PE, **linear attention with relative positional encoding** (R2 P1 from-scratch module), graph neural networks |
| `code/ch14_nlp.py` | Ch 14: Natural Language Processing | BPE training, Word2Vec/Skip-gram, BERT fine-tuning, HuggingFace `transformers` workflow, NLP pipeline debugging drills |
| `code/ch15_cv_generative.py` | Ch 15: Computer Vision and Generative Models | Autoencoders, VAE with ELBO, GANs, **DDPM forward/reverse process** (with seeded training demo), Stable Diffusion overview, FGSM adversarial attack, CV model judgment exercises |
| `code/ch16_strategy.py` | Ch 16: Round 2 Strategy | PINN reference implementation (R2 stretch topic), notebook triage drills |
| `code/ch17_round2_bridge.py` | Ch 17: Round 2 Bridge Exam | 355-point stretch test calibrated to 2026 R2 Day 1 P1 (linear attention) and Day 2 P3+P4 (diffusion + semi-supervised). Full solutions for all problems. |
| `code/ch18_round2_patterns.py` | Ch 18: R2 Problem Patterns | Inverse central-force-field recovery (R2 P2), latent-function mixture EM with `curve_fit` (R2 P5), semi-supervised geometric shape classification (R2 P4) |
| `code/ch19_round1_mock.py` | Ch 19: Round 1 Mock Exam | Nine-problem 300-point full-length Round 1 simulation matching the 2026 R1 format. Includes from-scratch PCA pipeline, ResNet-50 transfer learning, open-ended kNN with hidden test set. |

## Requirements

**Chapters 10–13** (foundations + transformers):
- PyTorch 2.0+
- NumPy

**Chapter 13.5 + 17 P2** (linear attention from scratch on FordA):
- Same as above + `scikit-learn` for FordA loader
- L4 GPU runtime if reproducing the 90-point R2 Problem 1 solution end-to-end

**Chapter 14** (NLP):
- HuggingFace `transformers` (`!pip install transformers` in Colab)
- `datasets` for the BPE corpus

**Chapter 15** (generative):
- PyTorch 2.0+
- For Stable Diffusion examples: `diffusers` (optional, pretrained-only)

**Chapter 18 + 19** (R2 patterns + R1 mock):
- `scipy.optimize.curve_fit`, `scipy.optimize.linear_sum_assignment` (Ch 18)
- `torchvision` for ResNet-50 + image augmentation (Ch 19 P7, P8)
- HuggingFace `datasets` raw URL access (Ch 19 P9 hidden test data)

All of the above are available in Google Colab without setup beyond the `!pip install` lines noted above.

## Quick Start

```python
# In Google Colab:
# 1. Open any chapter file
# 2. Run it top-to-bottom

# Example: run the linear-attention from-scratch module
!python code/ch13_transformers.py
```

Or copy individual functions/classes into your own notebook.

## Get the Book

*USAAIO Prep: Visual-First Guide to the USA AI Olympiad, Volume 2: Deep Learning & Advanced AI* is available on Amazon.

The code in Volume 2 builds directly on the foundations in [Volume 1](https://github.com/synapse-academic-press/usaaio-prep-v1) (linear algebra, probability, classical ML). Both books form a complete USAAIO preparation track.

## Errata

If you find an error in the code, please [open an issue](https://github.com/synapse-academic-press/usaaio-prep-v2/issues). Include the chapter number, file name, and a description of the problem. See [`ERRATA.md`](ERRATA.md) for known corrections already applied between editions.

## Disclaimer

This book and code are not affiliated with, endorsed by, or connected to the USA AI Olympiad (USAAIO), the International Olympiad in Artificial Intelligence (IOAI), or the Massachusetts Institute of Technology (MIT).

## License

© 2026 Synapse Academic Press. All rights reserved. See [LICENSE](LICENSE) for details.

---

**Companion to:** [USAAIO Prep Volume 1](https://github.com/synapse-academic-press/usaaio-prep-v1) (Foundations & Machine Learning).
