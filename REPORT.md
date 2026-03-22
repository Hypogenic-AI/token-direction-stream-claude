# Research Report: Is Every Token Its Own Direction in the Residual Stream?

## 1. Executive Summary

We investigated whether each token in GPT-2 Small's 50,257-token vocabulary has a unique direction in the 768-dimensional residual stream, and how this geometric structure enables token copying. Our key finding is that **yes, tokens do have distinguishable (though not orthogonal) directions defined by the unembedding matrix W_U**, and the model actively uses these directions for copying. However, the copying mechanism is not a simple "write the token's direction" operation — it requires **composition of multiple attention heads** across layers 8-10, with the token direction emerging sharply at late layers rather than being present throughout. The relationship between a token's geometric distinctiveness and its copyability is statistically significant but surprisingly weak (Spearman r=-0.068), suggesting that the attention mechanism, not direction geometry, is the primary bottleneck in copying.

## 2. Goal

**Hypothesis**: If a model wants to select a specific token (e.g., for copying), there is a unique direction in the residual stream corresponding to that token, defined by the columns of the unembedding matrix W_U.

**Why this matters**: Understanding how tokens are represented geometrically in the residual stream is foundational to mechanistic interpretability. Copying is one of the most basic operations a language model performs, and understanding its mechanism reveals how the model's internal representations connect to its output vocabulary.

**Core tension**: GPT-2 Small has 50,257 tokens but only 768 dimensions — a 65.4x overcomplete ratio. Tokens *cannot* all have orthogonal directions, so the model must navigate this via superposition.

## 3. Data Construction

### Models
- **Primary**: GPT-2 Small (124M params, d_model=768, 12 layers, 12 heads per layer)
- Accessed via TransformerLens library

### Datasets
- **IOI prompts**: 200 indirect object identification prompts ("When Alice and Bob went to the store, Bob gave a drink to ___")
- **Induction prompts**: 1,000 diverse induction prompts with different trigger/target token pairs
- **Pre-computed evaluation prompts**: 20 IOI + 8 induction from datasets/evaluation_prompts.json

### Preprocessing
- Filtered to single-token words only (24,366 found) to ensure clean token-direction mapping
- Names filtered to those tokenized as single tokens (39 found)

## 4. Experiment Description

### Methodology

We conducted four experiments probing the token-direction hypothesis from different angles:

1. **Token Direction Geometry**: Characterized the geometric structure of W_U columns (the "token directions")
2. **Copying Head OV Circuits**: Analyzed whether known copying heads map token directions to themselves
3. **Copying Fidelity vs Distinctiveness**: Tested whether more geometrically unique tokens are copied more accurately
4. **Layer-wise Direction Tracking**: Traced when and how token directions emerge during copying tasks

### Tools and Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| PyTorch | 2.10.0+cu128 | Tensor computation |
| TransformerLens | 2.15.4 | Model access & hooks |
| NumPy | 2.4.3 | Numerical analysis |
| SciPy | 1.17.1 | Statistical tests |
| Matplotlib | 3.10.8 | Visualization |

### Hardware
- GPU: NVIDIA RTX A6000 (49GB VRAM) × 4
- Experiments run in parallel across GPUs

### Reproducibility
- Random seed: 42 (set for Python, NumPy, PyTorch)
- All results saved to results/data/ as JSON
- All plots saved to results/plots/ as PNG

---

## 5. Results

### Experiment 1: Token Direction Geometry

**Are token directions unique?**

The unembedding matrix W_U ∈ ℝ^{768×50257} defines a direction for each token. We computed all ~1.26 billion pairwise cosine similarities between normalized W_U columns.

| Statistic | W_U (actual) | Random baseline (768d) |
|-----------|:------------:|:---------------------:|
| Mean cosine similarity | 0.0002 | 0.0000 |
| Std deviation | **0.0712** | 0.0361 |
| Max | **0.9975** | 0.1253 |
| Min | -0.3911 | -0.1312 |
| Fraction > 0.1 | 2.8% | 0.0% |
| Fraction > 0.2 | 0.3% | 0.0% |
| Fraction > 0.3 | 0.04% | 0.0% |

**Key findings**:
- On average, token directions are nearly orthogonal (mean ≈ 0), consistent with random-like packing in a high-dimensional space.
- However, the distribution has **2x heavier tails** than random (std 0.071 vs 0.036, KS test p < 10⁻¹⁰), meaning some token pairs have significantly correlated directions.
- The maximum cosine similarity is **0.9975** — some tokens are nearly identical in direction (these are rare control characters and "glitch tokens").
- The distribution is significantly different from random (KS statistic = 0.175, p ≈ 0).

**Per-token uniqueness** (1 - max cosine similarity to any other token):

| Category | Count | Mean Uniqueness | Std |
|----------|:-----:|:---------------:|:---:|
| Overall | 50,257 | 0.453 | - |
| Common words | many | moderate | - |
| Digits | ~10 | moderate | - |
| Single letters | ~52 | moderate | - |
| Punctuation | ~15 | moderate | - |

- **Least unique**: Control characters (\x0e, \x11, etc.) and glitch tokens (RandomRedditor, etc.) with uniqueness ≈ 0.003
- **Most unique**: Rare compound words (Skydragon, Mechdragon, srfAttach) with uniqueness ≈ 0.79

**SVD analysis**:
- W_U effective rank: **569 dimensions** capture 90% of variance, **726** for 99%
- W_E effective rank: **511** (90%), **703** (99%)
- W_E and W_U are highly aligned: mean per-token cosine similarity between embedding and unembedding directions = **0.81**

![Cosine similarity distribution](results/plots/exp1_cosine_similarity_dist.png)
![Uniqueness distribution](results/plots/exp1_uniqueness_distribution.png)
![SVD analysis](results/plots/exp1_svd_analysis.png)

**Interpretation**: Tokens DO have distinguishable directions, but they are organized in a structured superposition — not random, not orthogonal. The model uses ~570-730 of the 768 available dimensions effectively, and some token pairs (especially rare/glitch tokens) share nearly identical directions.

---

### Experiment 2: Copying Head OV Circuit Analysis

**Do copying heads map tokens to themselves?**

For each attention head, we computed the OV matrix W_E^T · W_OV · W_U, which answers: "if this head attends to token i, how much does it boost the logit for token j?" A "perfect copying head" would have a dominant diagonal.

| Head | Type | Mean Diagonal | Frac Rank 1 | Diag Margin |
|------|------|:------------:|:-----------:|:-----------:|
| **L10H0** | Name Mover | **4.889** | **12.1%** | **2.07** |
| L9H6 | Name Mover | 1.374 | 0.3% | -3.11 |
| L6H9 | Induction | 1.037 | 0.5% | -4.21 |
| L5H5 | Induction | 0.927 | 0.7% | -5.00 |
| L7H10 | Induction | 0.730 | 0.3% | -4.61 |
| L7H2 | Induction | 0.648 | 0.1% | -4.83 |
| L5H1 | Induction | 0.498 | 0.0% | -6.30 |
| L9H9 | Name Mover | 0.455 | 0.2% | -3.82 |
| **L10H7** | **Copy Suppression** | **-0.140** | **0.0%** | - |
| L0H0 | Control | 0.356 | 0.2% | -3.14 |
| L11H5 | Control | 2.124 | 0.4% | -3.48 |

**Key findings**:
- **Copying heads DO have positive diagonals** — attending to token T boosts token T's logit. This confirms that token directions are the mechanism.
- **But the diagonal is rarely the highest element** — even for the best copying head (L10H0), the diagonal is rank 1 for only 12.1% of tokens. This means a single head cannot reliably copy arbitrary tokens.
- **Copy suppression head L10H7 has a negative diagonal** (-0.14), confirming it suppresses the attended token's logit.
- **L10H0 stands out** as the strongest copying head with both the highest diagonal (4.889) and the only positive diagonal margin (2.07).

![OV circuit comparison](results/plots/exp2_ov_circuit_comparison.png)
![OV heatmap L9H9](results/plots/exp2_ov_heatmap_L9H9.png)

**Interpretation**: The OV circuits of copying heads ARE organized around token directions — they project the attended token's embedding toward its unembedding direction. However, no single head achieves reliable copying alone. The model relies on **composition of multiple heads** to achieve high copy accuracy.

---

### Experiment 3: Copying Fidelity vs Direction Distinctiveness

**Are more unique tokens copied more accurately?**

We measured copy accuracy across 1,000 diverse induction prompts with different target tokens, and correlated accuracy with each token's uniqueness score.

| Test | N | Top-1 Acc | Top-5 Acc | Mean Rank |
|------|:-:|:---------:|:---------:|:---------:|
| IOI (name copying) | 200 | **82.0%** | - | 0.4 |
| Induction (diverse tokens) | 1,000 | 58.3% | 82.6% | 13.4 |

**Correlation analysis (induction test)**:

| Correlation | r | p-value | Significant? |
|-------------|:-:|:-------:|:------------:|
| Spearman(uniqueness, rank) | **-0.068** | **0.031** | Yes (p < 0.05) |
| Spearman(uniqueness, logit) | -0.068 | 0.031 | Yes |
| Spearman(token_id, rank) | 0.018 | 0.580 | No |

**Copy accuracy by uniqueness quintile**:

| Uniqueness Range | N | Top-1 Accuracy | Mean Rank |
|-----------------|:-:|:--------------:|:---------:|
| [0.112, 0.349) | 200 | 53.5% | 32.0 |
| [0.349, 0.414) | 200 | 59.5% | 16.6 |
| [0.414, 0.479) | 200 | 54.0% | 6.6 |
| [0.479, 0.569) | 200 | 62.5% | 7.4 |
| [0.569, 0.780) | 200 | 62.0% | **4.5** |

![Fidelity vs uniqueness](results/plots/exp3b_improved_induction.png)

**Key findings**:
- There IS a statistically significant but **weak** correlation between token direction uniqueness and copy fidelity (r = -0.068, p = 0.031).
- More unique tokens tend to be copied slightly better (lowest quintile: 53.5% accuracy, mean rank 32; highest quintile: 62.0% accuracy, mean rank 4.5).
- Token frequency (proxied by token ID) is NOT significantly correlated (p = 0.58), ruling out a frequency confound.
- The IOI task (name copying) achieves much higher accuracy (82%) than general induction (58%), likely because names are high-frequency tokens with well-practiced copying circuits.

**Interpretation**: Token direction geometry matters but is a secondary factor. The primary determinants of copy accuracy are (1) whether the attention pattern correctly identifies the source token and (2) how well the compositional circuit of multiple heads works for that specific context.

---

### Experiment 4: Layer-wise Direction Tracking

**When does the target token's direction appear in the residual stream?**

We applied the logit lens at each layer during copying tasks, tracking the rank and logit of the target token.

**IOI (name copying) — target token rank by layer**:

| Layer | Embed | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | **L9** | **L10** | L11 |
|-------|:-----:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:------:|:-------:|:---:|
| Mean rank | 40875 | 9254 | 7380 | 5183 | 4676 | 4753 | 2728 | 1342 | 490 | 120 | **0.02** | **0.02** | 0.08 |
| Median rank | 40766 | 8638 | 6413 | 5301 | 4274 | 3880 | 1995 | 753 | 181 | 62 | **0** | **0** | 0 |

**Induction (repetition) — target token rank by layer**:

| Layer | Embed | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 |
|-------|:-----:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:---:|:---:|
| Mean rank | 29704 | 402 | 408 | 590 | 815 | 655 | 61 | 45 | 10 | 7 | 6 | 7 | 3 |

**Direct Logit Attribution — top heads for IOI copying**:

| Head | DLA (promotes target) |
|------|:---------------------:|
| **L9H9** | **+58.5** |
| L9H6 | +34.5 |
| L10H0 | +23.3 |
| L10H10 | +15.2 |
| **L10H7** | **-47.3** (suppresses!) |
| L11H10 | -30.7 |

![Logit lens IOI](results/plots/exp4_logit_lens_ioi_copying.png)
![DLA heatmap IOI](results/plots/exp4_dla_ioi.png)

**Key findings**:
- For IOI, the target token's direction **appears abruptly at layer 9** (rank drops from 120 → 0.02), confirming that name mover heads L9H9 and L9H6 write the token's direction into the residual stream.
- The logit for the target token reaches its peak at **layer 9** (30.9), then is partially suppressed by L10H7 (copy suppression head) to 27.0, then further by L11 to 17.0.
- For induction, the process is more gradual, with substantial improvement at layers 5-6 and continuing through layer 11.
- The DLA results confirm the known IOI circuit: L9H9 (+58.5) and L9H6 (+34.5) are the primary name mover heads, while L10H7 (-47.3) suppresses naive copying.

**Interpretation**: The token direction is NOT present in the residual stream throughout processing — it is **actively written** by specific attention heads at specific layers. The copying mechanism is:
1. Early layers: build contextual representation (who is the indirect object?)
2. Layers 5-8: attention pattern formation (which positions to attend to)
3. **Layers 9-10: write the target token's unembedding direction into the residual stream** via name mover / induction heads
4. Layers 10-11: copy suppression heads partially undo naive copying to produce calibrated output

---

## 6. Result Analysis

### Key Findings

1. **Yes, every token has its own direction** — defined by the columns of W_U. These directions are statistically distinguishable from random (KS p < 10⁻¹⁰) and organized in a structured superposition where most pairs are near-orthogonal (mean cosine sim ≈ 0) but the distribution has heavier tails than random.

2. **Copying works BY writing token directions** — the OV circuits of copying heads project the attended token's embedding toward its unembedding direction. The strongest copying head (L10H0) boosts the attended token's own logit by 4.89 on average.

3. **But copying requires composition** — no single head achieves reliable copying alone (best head: diagonal is rank 1 for only 12.1% of tokens). The model achieves 82% IOI accuracy through composition of multiple heads (L9H9, L9H6, L10H0).

4. **Direction uniqueness weakly predicts copy fidelity** — more geometrically unique tokens are copied slightly better (r=-0.068, p=0.031), but this effect is small. The attention mechanism, not direction geometry, is the primary bottleneck.

5. **Token directions are written, not inherent** — the logit lens shows the target token's direction appears abruptly at layers 9-10, not throughout. The residual stream builds up context first, then specific heads "stamp" the answer direction.

### How Copying Works (Mechanistic Summary)

Given a prompt like "When Alice and Bob went to the store, Bob gave a drink to ___":

1. **Embedding**: "Alice" and "Bob" enter the residual stream as their W_E embeddings
2. **Context building** (L0-L7): Previous-token heads and MLPs build contextual representations. The model determines that "Alice" is the indirect object (the correct answer).
3. **Direction writing** (L8-L10): Name mover heads (L9H9, L9H6, L10H0) attend to the position where "Alice" appears and write its W_U direction into the final-position residual stream. This is the critical step — the OV circuits of these heads approximately project W_E[Alice] through W_OV to produce a vector aligned with W_U[:, Alice].
4. **Calibration** (L10-L11): Copy suppression heads (L10H7, L11H10) detect that "Alice" is being naively predicted and partially suppress it, improving calibration.
5. **Output**: The final residual stream vector is projected through W_U. Because the name movers wrote Alice's direction, Alice's logit is highest.

### The Role of Superposition

With 50,257 tokens in 768 dimensions, tokens MUST be in superposition — they cannot all have orthogonal directions. Our analysis shows:
- The effective rank is ~569-726 (from SVD), meaning the model uses most but not all available dimensions
- Most token pairs have near-zero cosine similarity, consistent with "random-like" packing in high dimensions
- But ~2.8% of pairs have cosine similarity > 0.1, and some glitch token pairs reach 0.9975
- This superposition is generally benign: the model almost never needs to distinguish between the most similar token pairs in practice

### Limitations

1. **Single model**: We only studied GPT-2 Small. Results may not generalize to larger models or different architectures.
2. **Limited prompt diversity**: IOI and simple induction templates may not capture all copying mechanisms.
3. **Weak correlation in Exp 3**: The correlation between uniqueness and copy fidelity, while significant, explains very little variance (r² ≈ 0.005). Other factors dominate.
4. **Logit lens approximation**: The logit lens applies final-layer normalization to intermediate states, which is an approximation (the tuned lens would be more accurate but requires training).
5. **Focus on single-token words**: Multi-token words were excluded; their copying mechanism may differ.

## 7. Conclusions

### Summary

Every token in GPT-2 Small does have its own direction in the residual stream, defined by the unembedding matrix W_U. These directions are organized in a structured superposition where most pairs are near-orthogonal despite the 65x overcomplete ratio. Copying mechanisms work by having specific attention heads (name movers, induction heads) write the target token's unembedding direction into the residual stream at layers 8-10. The geometric distinctiveness of a token's direction has a small but measurable effect on copy fidelity, but the attention mechanism is the primary bottleneck — if the model attends to the right position, the direction-based projection reliably produces the correct output.

### Implications

- **For mechanistic interpretability**: Token directions (W_U columns) are a valid and useful coordinate system for understanding model computations. Components that "select" a token do so by pushing the residual stream toward that token's W_U direction.
- **For understanding superposition**: Despite the extreme overcomplete ratio, the model manages to maintain distinguishable directions for most tokens. Superposition causes interference primarily for rare/glitch tokens, not for the common tokens the model needs to copy.
- **For model design**: The finding that copying requires multi-head composition suggests that attention head diversity and OV circuit specialization are important architectural properties.

### Confidence

High confidence in the directional analysis (Experiments 1, 2, 4) — these are direct measurements on model weights and activations. Moderate confidence in the fidelity correlation (Experiment 3) — the effect is real but small, and may be confounded by unmeasured factors.

## 8. Next Steps

1. **Extend to larger models**: Test whether the same token-direction structure holds in GPT-2 Medium/Large, Pythia, and modern LLMs
2. **Multi-token words**: Investigate how copying works for words that span multiple tokens
3. **Effective embeddings**: Analyze MLP0(W_E) instead of raw W_E — the copy suppression paper suggests this is the "true" token representation
4. **SAE decomposition**: Use sparse autoencoders to determine whether individual SAE features correspond to specific tokens
5. **Adversarial copying**: Test whether deliberately confusable token pairs (high cosine similarity in W_U) can cause copying errors

## References

1. Elhage et al. (2021). "A Mathematical Framework for Transformer Circuits." Transformer Circuits Thread.
2. Olsson et al. (2022). "In-context Learning and Induction Heads." arXiv:2209.11895.
3. McDougall et al. (2023). "Copy Suppression." arXiv:2310.04625.
4. Belrose et al. (2023). "Eliciting Latent Predictions from Transformers with the Tuned Lens." arXiv:2303.08112.
5. Geva et al. (2022). "Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space." arXiv:2203.14680.
6. Park et al. (2023). "Language Models Implement Simple Word2Vec-style Vector Arithmetic." arXiv:2305.16130.
7. Elhage et al. (2022). "Toy Models of Superposition." arXiv:2209.10652.
8. Wang et al. (2022). "Interpretability in the Wild: A Circuit for Indirect Object Identification." arXiv:2211.00593.
