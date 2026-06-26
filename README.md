[project_summary_en.md](https://github.com/user-attachments/files/29380213/project_summary_en.md)
# GFP Sequence Optimization Project — Full Process and Strategy

## Objective

Design novel GFP sequences that simultaneously achieve **high brightness and low ΔG (high thermodynamic stability)** by training a Conditional Variational Autoencoder (CVAE) on GFP sequence–property data. The final goal is to produce original sequences that do not match any existing wild-type consensus, suitable for competition submission.

---

## 1. Data Overview

### 1.1 Data Source

- **File**: `GFP_data_with_dG.xlsx` (sheet: "brightness")
- **Total entries**: 141,572 rows → **141,144 sequences** after filtering
- **Columns**: aaMutations, GFP type, Brightness, ΔG, Sequence

### 1.2 Properties of the Four GFP Types

| GFP Type | Sequences | Length | Brightness (top 50 avg.) | ΔG (top 50 avg.) | Key Strength |
|---|---|---|---|---|---|
| **cgreGFP** | 24,516 | 235 aa | **4.530** | −26.12 | **Highest brightness** |
| ppluGFP | 31,402 | 222 aa | 4.350 | +1.29 | Bright but unstable |
| **amacGFP** | 33,511 | 238 aa | 4.183 | **−30.50** | **Most stable** |
| avGFP | 51,715 | 238 aa | 3.904 | −9.86 | Moderate on both axes |

### 1.3 Preprocessing

- Removed 425 entries containing "ERROR" in the sequence field
- Excluded sequences with non-standard amino acid characters
- Padded all sequences to the maximum length of 238
- Standardized Brightness and ΔG using `StandardScaler`
- Train/validation split: 90%/10% (random_state=42)

---

## 2. Model Design and Training

### 2.1 Architecture: Conditional VAE (CVAE)

The model reconstructs amino acid sequences while simultaneously predicting Brightness and ΔG from the latent representation.

| Component | Architecture |
|---|---|
| **Encoder** | Embedding(21, 64) → Conv1D(64→256, k=5) → Conv1D(256→256, k=5) → Conv1D(256→256, k=3) → AdaptiveAvgPool → [concat properties] → FC(258→256) → μ, log σ² (dim=32) |
| **Decoder** | FC(34 → 256×238) → Conv1D(256→256, k=3) → Conv1D(256→256, k=5) → Conv1D(256→21, k=5) → logits |
| **Property Predictor** | FC(32→128) → GELU → FC(128→64) → GELU → FC(64→2) |

- **Latent dimension**: 32
- **Vocabulary size**: 21 (20 amino acids + padding token)
- **Total parameters**: 3,387,863

### 2.2 Loss Function

```
Total Loss = Recon Loss + kl_weight × KL Loss + prop_weight × Property Loss
```

| Loss Term | Definition | Purpose |
|---|---|---|
| **Reconstruction** | Cross-entropy (ignore_index=PAD) | Per-position amino acid recovery |
| **KL Divergence** | −0.5 × mean(1 + log σ² − μ² − exp(log σ²)) | Latent space regularization |
| **Property** | MSE(predicted, true) | Brightness/ΔG prediction accuracy |

- **KL annealing**: kl_weight linearly increased from 0 to 1 over the first 10 epochs to prevent posterior collapse
- **prop_weight**: fixed at 1.0

### 2.3 Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW (lr=1e−3, weight_decay=1e−5) |
| Scheduler | CosineAnnealing (T_max=50) |
| Gradient clipping | max_norm=1.0 |
| Batch size | 256 |
| Epochs | 50 (fixed; no early stopping) |
| Device | NVIDIA GeForce GTX 1660 Ti (6 GB VRAM, CUDA 12.0) |
| Python | 3.12.13 (managed by uv) |
| PyTorch | 2.5.1+cu121 |

> **Note**: Training was initially started on CPU with Python 3.14 and ran for over 13 hours without completing. After switching to Python 3.12 with CUDA-enabled PyTorch, all 50 epochs finished in approximately 15 minutes.

### 2.4 Training Results

| Metric | Final Value |
|---|---|
| Best validation loss | 0.1505 (Epoch 2) |
| Final total loss (val) | 0.2121 |
| Final reconstruction loss (val) | 0.0870 |
| Final KL loss (val) | 0.0995 |
| Final property loss (val) | 0.0255 |
| **Amino acid accuracy (val)** | **98.55%** |

- Negligible train/val gap — no overfitting observed
- The initial rise in total loss is expected behavior from KL annealing
- Training curves: `training_curves.png`

---

## 3. Latent Space Analysis

### 3.1 Visualization Method

- **Algorithm**: t-SNE (20,000 randomly sampled points, perplexity=50, max_iter=1,000)
- **Output**: `latent_space.png`

### 3.2 Key Findings

- **By GFP type**: The four types form well-separated clusters, confirming that the VAE encodes type-level information into the latent space
- **By Brightness**: A continuous gradient of brightness values is visible within each cluster
- **By ΔG**: Stability values are likewise structurally distributed across the space

These results demonstrate that the latent space captures **continuous functional features** rather than merely memorizing sequences.

---

## 4. Sequence Generation: Iterative Strategy and Pivots

### Phase 1: Constrained Optimization within the Training Distribution

#### Method
1. Selected the top 100 sequences across all GFP types by a combined rank of Brightness and ΔG
2. Used gradient-based optimization in latent space starting from the mean latent vector, maximizing Brightness and minimizing ΔG
3. Applied a distribution penalty (Mahalanobis distance) and clipping to keep z within the training distribution

#### Results
- Generated 10 sequences with Brightness ≈ 4.38 and ΔG ≈ −21 (`generated_sequences.csv`)
- All sequences were found to be **100% identical to the cgreGFP wild-type consensus**

#### Analysis
- The top 100 sequences comprised 53 cgreGFP and 45 ppluGFP — **zero avGFP entries**
- Distribution constraints were too strong, causing the decoder's argmax to always output the WT residue at every position
- With 98.55% amino acid accuracy, the WT residue probability dominates at nearly all positions
- Structural prediction confirmed that the generated sequences fold identically to wild type

### Phase 2: Data-Driven Mutation Scanning

#### Method
1. Statistically quantified the effect of every single mutation observed in the cgreGFP dataset on Brightness and ΔG
2. Evaluated promising mutations and their combinations using the VAE's property predictor

#### Results
- Identified 1,651 unique mutations in the dataset
- **cgreGFP WT was already near-optimal** within the data
- Every single mutation reduced either Brightness or ΔG compared to WT
- Even the best multi-mutation combinations could not surpass WT performance (Brightness=4.45, ΔG=−26.8)

#### Lesson Learned
Optimization within a single GFP type has reached its ceiling. **Incorporating features from a different GFP type** is necessary to break through.

### Phase 3: Interpolation Landscape Survey Across GFP Types

#### Method
Linearly interpolated between all six pairwise combinations of GFP types in latent space (alpha from 0.05 to 0.95, in steps of 0.05), and observed how Brightness and ΔG change along each interpolation path.

#### Results: Interpretation of `chimera_landscape.png`

**Top-left — cgreGFP → avGFP**
- Brightness: 4.45 → 3.90 (sharp decline)
- ΔG: −26 → −10 (destabilized)
- **Verdict: Both metrics worsen. No value in this direction.**

**Top-center — cgreGFP → amacGFP (selected direction)**
- Brightness: 4.45 → 4.10 (gradual decline of only ~8%)
- ΔG: −26 → −30 (substantial stability gain)
- **Verdict: Minimal brightness sacrifice with significant stability improvement. The most efficient trade-off among all six directions.**

**Top-right — cgreGFP → ppluGFP**
- Brightness: 4.45 → 4.35 (well maintained)
- ΔG: −26 → 0 (catastrophic destabilization)
- **Verdict: Brightness is preserved, but stability is completely lost. Extremely high experimental risk — proteins with near-zero ΔG may fail to fold.**

**Bottom row (three panels)** — All combinations starting from avGFP or ppluGFP operate at lower baselines and cannot produce candidates competitive with the cgreGFP-based approaches.

#### Conclusion
**Only the cgreGFP → amacGFP direction enables a "best-of-both-worlds" outcome**, combining cgreGFP's superior brightness with amacGFP's exceptional stability.

### Phase 4: Chimera Optimization in the cgreGFP–amacGFP Corridor (Final Method)

#### Method
1. Computed mean latent vectors for the top 50 sequences of cgreGFP and amacGFP
2. Defined the midpoint between these two vectors as the corridor center
3. Explored 360 initial conditions by varying:
   - Alpha (interpolation ratio): 0.15–0.60
   - Noise scale: 0.2–0.8
   - Corridor weight (constraint strength): 0.5–2.0
4. From each starting point, ran 80 steps of gradient-based optimization:
   - Objective: −Brightness + 0.3 × ΔG (maximize brightness, minimize ΔG)
   - Constraint: corridor penalty (distance from midpoint)
5. Decoded the optimized latent vectors into sequences, retaining only those with ≥1 mutation from cgreGFP WT

#### Results
- Generated **66 unique chimeric sequences**
- Mutation count from cgreGFP WT: 1 to 40
- **All candidates surpass both cgreGFP and amacGFP** in predicted Brightness and ΔG
- Top 20 sequences saved to `best_chimeras.csv`

---

## 5. Final Selection: TOP 6 Chimeric Sequences

### 5.1 Selection Criteria

1. **Pareto optimality**: Prioritized sequences on the Pareto front in the Brightness vs. ΔG space — sequences not dominated by any other candidate on both metrics
2. **Combined score**: Normalized Brightness + normalized ΔG (maximized in both directions)
3. **Portfolio diversification**: The initial TOP 5 were biased toward high brightness. A 6th sequence was added as the "stability champion" to ensure full coverage of the Pareto front

### 5.2 TOP 6 Sequences

| Rank | Brightness | ΔG (kcal/mol) | # Mutations | Mutations (from cgreGFP) | Profile |
|---|---|---|---|---|---|
| **1** | 5.785 | −33.67 | 9 | I50T; A61V; S66Y; S94Q; D96R; N103D; E165F; F185N; I222E | Brightness-focused |
| **2** | 5.809 | −36.24 | **2** | D96R; F185N | **Minimal mutation** |
| **3** | 5.592 | −35.99 | 7 | I50T; A61V; S94Q; D96R; N103D; F185N; I222E | Balanced |
| **4** | 5.353 | −36.54 | 8 | A61V; S94Q; D96R; N103D; K110G; H145F; F185N; V225S | Balanced |
| **5** | 5.390 | −37.18 | 12 | A61V; S94Q; D96R; N103D; K110G; H145F; F185N; T203C; S207I; I222E; E224F; V225S | Stability-leaning |
| **6** | 4.945 | **−42.14** | 9 | T44I; F72A; H145F; R157A; K158N; Q184T; T203C; E224F; V225S | **Stability champion** |

#### Comparison with Parental Wild Types

| Reference | Brightness | ΔG |
|---|---|---|
| cgreGFP (top 50 avg.) | 4.530 | −26.12 |
| amacGFP (top 50 avg.) | 4.183 | −30.50 |
| **TOP 6 range** | **4.945–5.809** | **−33.67 to −42.14** |

All six candidates exceed both parental types on both metrics.

### 5.3 Recurrent Beneficial Mutations

Mutations appearing across multiple TOP 6 sequences represent positions that the VAE consistently identifies as advantageous.

| Mutation | Frequency in TOP 6 | Putative Effect |
|---|---|---|
| **F185N** | 5/6 | Present in nearly all candidates; most critical mutation |
| **D96R** | 4/6 | Major contributor to brightness enhancement |
| S94Q | 3/6 | Stability improvement |
| N103D | 3/6 | Brightness enhancement |
| A61V | 3/6 | Structural stabilization |
| H145F | 3/6 | Chromophore-proximal stabilization |
| T203C | 3/6 | Structural stabilization |
| E224F | 3/6 | C-terminal stabilization |
| V225S | 3/6 | C-terminal stabilization |

### 5.4 Application-Specific Selection Guide

The six sequences are distributed across the Pareto front, enabling purpose-driven selection:

- **Minimize experimental cost** → TOP 2 (only 2 mutations)
- **Maximize brightness** → TOP 1 or TOP 2
- **Maximize stability** → TOP 6 (ΔG = −42.14)
- **Balanced performance** → TOP 3–5

---

## 6. Rationale: Why the cgreGFP–amacGFP Direction?

### 6.1 Systematic Elimination of Alternatives

The six-panel interpolation landscape (`chimera_landscape.png`) evaluated all pairwise GFP type combinations:

| Pair | Brightness Trend | ΔG Trend | Verdict |
|---|---|---|---|
| cgreGFP → avGFP | Sharp decline | Worsens | ✗ Both degrade |
| **cgreGFP → amacGFP** | **Gradual decline** | **Significant gain** | **✓ Efficient trade-off** |
| cgreGFP → ppluGFP | Maintained | Catastrophic loss | ✗ Stability destroyed |
| avGFP → amacGFP | Low baseline | Improves | △ Weak starting point |
| ppluGFP → amacGFP | Low baseline | Improves | △ Weak starting point |
| ppluGFP → avGFP | Low | Low | ✗ No benefit |

### 6.2 Leveraging the Smooth VAE Latent Space

The VAE's latent space is **continuous and smooth**, meaning that intermediate points between two GFP type clusters decode into sequences that **do not exist in either parental type's data**. This enables:

1. **Retention** of cgreGFP's high-brightness features
2. **Introduction** of amacGFP's high-stability features
3. **Joint optimization** via gradient descent — not a simple average, but an active search for sequences that maximize both properties simultaneously

This "best-of-both-worlds" capability is the fundamental advantage of VAE-based chimeric design over conventional approaches such as single-type directed evolution or consensus engineering.

---

## 7. Caveats and Future Directions

### Caveats

- The TOP 6 predicted values lie **outside the training data distribution** (training data Brightness max = 4.6, whereas predictions reach 5.8). VAE predictions may be **optimistically biased** in this extrapolation regime
- Structural predictions confirm that generated sequences **overlay closely with wild-type structures**, preserving the GFP beta-barrel fold
- All sequences are cgreGFP-based; sequence identity to avGFP is approximately 6%

### Future Directions

- Structural validation via AlphaFold or other folding predictors
- Molecular dynamics simulations for stability confirmation
- Experimental characterization of fluorescence properties and thermostability

---

## 8. Generated File Inventory

### Scripts

| File | Description |
|---|---|
| `train_vae.py` | CVAE training script |
| `analyze_and_generate.py` | Latent space analysis and initial generation |
| `generate_only.py` | Constrained sequence generation (Phase 1) |
| `generate_mutants.py` | Data-driven mutation scanning (Phase 2) |
| `generate_chimera.py` | Interpolation landscape survey across GFP types (Phase 3) |
| `generate_best_chimera_v2.py` | cgreGFP–amacGFP chimera optimization (Phase 4) |
| `select_top5.py` | TOP 5 selection and visualization |
| `plot_top6.py` | TOP 6 plot with stability champion |
| `plot_top6_clean.py` | Clean TOP 6 visualization |
| `plot_combined.py` | Combined candidate overview plot |

### Model and Data Artifacts

| File | Description |
|---|---|
| `cvae_best.pt` | Best model weights (Epoch 2, val loss = 0.1505) |
| `cvae_final.pt` | Final model weights (Epoch 50) |
| `scaler.pkl` | StandardScaler for Brightness/ΔG |
| `model_config.pkl` | Model configuration (max_len, latent_dim, etc.) |

### Output Data

| File | Description |
|---|---|
| `generated_sequences.csv` | Phase 1: Initial generated sequences (10 sequences; converged to cgreGFP WT) |
| `generated_mutants.csv` | Phase 2: Mutation scanning results |
| `best_chimeras.csv` | Phase 4: Top 20 chimera candidates |
| `final_chimera_candidates.csv` | Final chimera candidates (20 sequences with mutation annotations) |
| `final_chimera_sequences.fasta` | All 20 candidates in FASTA format |
| `top5_chimeras.csv` | TOP 5 sequence details |
| `top6_chimeras.csv` | **TOP 6 sequence details (final selection)** |

### Visualizations

| File | Description |
|---|---|
| `training_curves.png` | Training curves (4-panel: total loss, reconstruction, KL, accuracy) |
| `latent_space.png` | t-SNE latent space mapping (colored by GFP type, Brightness, ΔG) |
| `chimera_landscape.png` | Six-panel interpolation landscape (basis for direction selection) |
| `best_chimera_landscape.png` | cgreGFP–amacGFP optimization results |
| `generated_vs_original.png` | Initial generation vs. original data distribution |
| `top5_selection.png` | All candidates + TOP 6 integrated 2D plot |
| `top6_plot.png` | **TOP 6 dedicated plot (final deliverable)** |
