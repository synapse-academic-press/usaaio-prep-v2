# Errata — USAAIO Prep Volume 2: Deep Learning & Advanced AI

This page lists corrections, clarifications, and content updates that have been
applied to the printed book between editions. The companion `code/` directory in
this repository is always kept in sync with the latest edition.

---

## Edition 1.2 (April 2026)

### Numerical expected-output corrections

- **Ch 19 R1 Mock Problem 5 — re-executed all numerical outputs.** The v1.1
  patch correctly unified the covariance convention to `1/N` but mechanically
  rescaled stale numbers from a prior version of the problem. v1.2
  re-executes the canonical seed-42 starter code and updates every printed
  expected output to match what students actually see when they run the
  printed code:
  - (5.1) Column means: `[2.96, 6.91]` → `[3.07, 6.99]`
  - (5.4) Covariance: `[[3.82, 2.88], [2.88, 8.70]]` → `[[3.58, 2.64], [2.64, 8.33]]`
  - (5.6) Eigenvalues: `[10.32, 2.20]` → `[9.50, 2.40]`
  - (5.6) Note (trace): `12.52` → `11.90`
  - (5.7) Variance ratio: `82.4%` → `79.8%`
  - (5.9), (5.10) Reconstruction error: `2.19` → `2.40`
  - (5.12) Singular values: now explicitly listed as `[43.59, 21.92]`
  in an Approximate output block

- **Ch 15.4 DDPM training demo.** Added `torch.manual_seed(42)` to the demo
  block so the printed loss ranges are reproducible. The expected-output
  comment block already promised seeded output; v1.2 makes the code match
  the comment.

### Typography corrections

- **Square-root vinculum across multiple sections.** Plaintext Unicode `√`
  (U+221A) glyph has no horizontal overline (vinculum) extending across the
  radicand, leaving expressions like `√(1 − ᾱ_t)` ambiguous. Converted to
  KaTeX `\sqrt{...}` rendering in four locations:
  - **Ch 11 §11.5 BatchNorm step 3** (SVG figure: added
    `<tspan text-decoration="overline">` around the radicand since KaTeX
    cannot render inside SVG `<text>` elements)
  - **Ch 13 p134 Competition Tip callout:** `√d_k` → `$\sqrt{d_k}$`
  - **Ch 15 §15.4 DDPM throughout:** every formula in the Forward Process,
    Advanced telescoping derivation, Reverse Process, simplified training
    loss, Advanced ELBO derivation, training algorithm, and
    Score-Matching connection now uses display-math KaTeX with proper
    vinculums
  - **Appendix F Diffusion Models reference card** + Adam optimizer
    formula now use KaTeX

### KDP layout corrections

- **Ch 15 §15.4 ELBO equation (p278).** The L_VLB display equation was wider
  than the print page and the final term `D_KL(q(x_T | x_0) || p(x_T))`
  was being clipped past the page edge. Split into `\begin{aligned}`
  blocks so each line fits within the print width.

- **Ch 15 §15.4 log-posterior equation (p282).** Same issue with the long
  Step 2 expression containing `+ const.` Split into aligned blocks.

- **Ch 17 P2 attention solution (p382).** Long shape-annotation comments
  on lines 1424–1425 were extending past the gutter. Refactored the
  shape annotations to their own lines using `# Shape: (B, H, T, T, d)`
  comments above the relevant statements rather than trailing comments.

- **Ch 18 §18.3 EM step (p414).** Long Python lines in the M-step
  `curve_fit(...)` call (102 chars) were extending past the gutter.
  Broke into multi-line form with intermediate variables; same for
  the synthetic-data generation lines.

- **Ch 12 §12.8 train log (p114), Ch 13 §13.5 (p164), Ch 18 §18.3 init
  (p412).** Shortened Python comment templates so trailing words no
  longer reach the gutter (`val err_src` → `err_src`; multi-line
  comment splits; section-header comment shortening).

### Build-pipeline corrections

- Edition string on the copyright page (p7) now reads
  *"First Edition, 2026 (revision 1.2)"* so readers can identify which
  printing they have.

---

## Edition 1.1 (April 2026)

### Structural reorganization

- **Ch 17 retitled "Round 2 Bridge Exam — Deep Learning Under Contest
  Conditions"** (was simply "Practice Test"). The chapter is a
  Round-2-difficulty stretch test, not the Round 1 readiness benchmark.
  Added explicit framing distinguishing it from Ch 9 (Vol 1 Topic Check)
  and Ch 19 (Round 1 Mock).

- **Ch 19 promoted to a main chapter** from the prior Appendix G slot.
  This is the book's canonical **Round 1 Mock Exam** — nine problems,
  300 points, 180 minutes, calibrated against the 2026 Round 1 format.
  Cross-references throughout the book (Ch 9, Ch 16 §16.6, Ch 17, the
  Vol 2 preface, and the Vol 1 → Vol 2 handoff in Vol 1 Ch 9) updated
  to point readers at Ch 19 as the calibrated readiness benchmark.

### New material

- **Ch 10 §10.10 — Fill-It and Fix-It Drills.** Six PyTorch authoring
  drills targeting the most common exam failure modes (forward-pass
  completion, dtype, device placement, broadcasting, multi-label loss,
  batched matmul shape).

- **Ch 13 §13.5.0 — Linear Attention Intuition Bridge.** New subsection
  before the formal derivation, with a tiny worked numerical example
  showing how factoring `phi(K)^T V` saves the `T^2` cost. Plus two
  scaffolded exercises (complexity crossover; impossibility of finite
  feature maps reproducing `exp` exactly).

- **Ch 14 §14.9 — NLP Pipeline Debugging.** Three drills covering masking
  bugs in BERT fine-tuning, pooling-strategy selection, and tokenization
  / vocabulary-size mismatch.

- **Ch 15 §15.9 — CV Model Judgment.** Two diagnose-and-decide problems:
  transfer-vs-scratch ranking with limited data, and reading a confusing
  validation curve.

- **Ch 16 §16.5 — First-60-Seconds Triage.** Eight-item checklist for
  open-ended notebook problems (R1 P9, R2 P4) plus two diagnostic drills.

### Cross-volume notation

- **Ch 19 R1 Mock Problem 5 PCA pipeline** unified covariance normalization
  to `1/N`, matching the Vol 1 v1.2 "Notation note" in §3.5. Five
  sub-parts updated: 5.5 problem statement, 5.3 solution prose with
  cross-reference to Vol 1, 5.4 solution code (`(1.0 / N)` divisor),
  5.10 reconstruction error formula (`λ_2 × N`, was `λ_2 × (N-1)`),
  5.12 SVD identity (`σ_i = √(λ_i × N)`, was `√(λ_i × (N-1))`).

### Front-matter corrections

- **Vol 2 preface — three-tier topic classification.** Replaced any
  implicit "mirrors syllabus point by point" claim with an explicit
  three-tier classification (USAAIO Core / Syllabus Enrichment / IOAI
  Bridge). Each chapter opener cites which tier the chapter sits in,
  so students can prioritize under time pressure.

### Figure / typography corrections

- **SEE IT / PROVE IT / BUILD IT label clipping** fixed across all
  box-bearing pages. Same root cause as Vol 1 v1.1: build-pipeline
  emoji-font stripping was leaving orphan `Tj` operators in PDF
  content streams. Fix is at-source: emoji codepoints are stripped
  from the markdown before pandoc runs.

- **Ch 15.4 DDPM training expected output.** Replaced the previous
  "Loss converges near 1.0" claim (which was the *untrained* loss)
  with the actual converged loss range (~0.20 last-100 average,
  per-step variation 0.15–0.35 due to stochastic timestep sampling).

---

## Reporting an error

If you find an error not listed here, please open an issue at
[github.com/synapse-academic-press/usaaio-prep-v2/issues](https://github.com/synapse-academic-press/usaaio-prep-v2/issues)
with the chapter, page number, and a short description. We collect every
report and apply the fixes in the next revision.
