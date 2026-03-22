# Research Plan: Is Every Token Its Own Direction in the Residual Stream?

## Motivation & Novelty Assessment

### Why This Research Matters
Transformer models must select specific tokens for output — e.g., when copying a name from context. Understanding *how* the model represents token identity in the residual stream is fundamental to mechanistic interpretability. If each token has a unique direction, this provides a clean geometric picture of how attention heads, MLPs, and the unembedding matrix collaborate. If not, the copying mechanism must work differently than the naive "write the token's direction" story.

### Gap in Existing Work
Prior work has studied *specific* copying circuits (induction heads, name movers, copy suppression) and shown they use the unembedding matrix columns as token directions. But no study has systematically asked: (1) Are these directions actually unique/distinguishable for all 50K+ tokens? (2) How does the extreme overcomplete ratio (65x more tokens than dimensions) affect copying fidelity? (3) What is the geometry of these directions — are they random-like or structured?

### Our Novel Contribution
We provide the first systematic characterization of token directions across the entire vocabulary, measuring:
- Whether each token's unembedding direction is sufficiently unique to support copying
- How the OV circuits of known copying heads map between token directions
- Whether copying accuracy correlates with the geometric distinctiveness of a token's direction
- The role of superposition in enabling 50K tokens to coexist in 768 dimensions

### Experiment Justification
- **Experiment 1 (Token Direction Geometry)**: Needed to establish whether tokens actually have unique directions, or whether many tokens share similar directions. This is the foundational measurement.
- **Experiment 2 (Copying Head OV Analysis)**: Needed to verify that copying heads work by mapping token directions to themselves (the W_E^T W_OV W_U ≈ I hypothesis from Elhage et al.).
- **Experiment 3 (Copying Fidelity vs Direction Distinctiveness)**: Needed to test the causal link — if token directions matter for copying, tokens with more distinctive directions should be copied more reliably.
- **Experiment 4 (Layer-wise Direction Evolution)**: Needed to understand whether token directions are fixed or evolve through layers, and how this affects the copying mechanism.

## Research Question
Does each token in a transformer's vocabulary have a unique direction in the residual stream, and if so, how does this geometric structure enable copying mechanisms?

## Hypothesis Decomposition
H1: The columns of W_U (unembedding matrix) define a unique direction for each token, and these directions are sufficiently distinguishable despite the 65x overcomplete ratio.
H2: Copying heads (induction heads, name movers) work by writing the attended token's unembedding direction into the residual stream.
H3: Tokens with more distinctive unembedding directions are copied more accurately by the model.
H4: Token directions undergo systematic transformation through layers but maintain their identity-encoding function.

## Proposed Methodology

### Approach
Use TransformerLens to access GPT-2 Small internals. Analyze the geometry of W_U and W_E, measure OV circuits of known copying heads, and test copying fidelity on controlled prompts.

### Experimental Steps

#### Experiment 1: Token Direction Geometry
1. Extract W_U and W_E from GPT-2 Small
2. Compute pairwise cosine similarity statistics (full distribution)
3. Compare with random baseline (random 50K vectors in 768d)
4. Compute per-token "uniqueness score" (negative max cosine sim with any other token)
5. Analyze by token type: letters, digits, common words, rare tokens, punctuation
6. Effective rank analysis via SVD
7. Compare raw embeddings W_E vs. effective embeddings MLP0(W_E)

#### Experiment 2: Copying Head OV Analysis
1. Identify known copying heads in GPT-2 Small (from literature: induction heads, name movers)
2. For each copying head, compute W_E^T · W_OV · W_U
3. Measure diagonal dominance (does attending to token T boost token T's logit?)
4. Visualize the OV matrix for subsets of tokens
5. Compare with non-copying heads as control

#### Experiment 3: Copying Fidelity vs Direction Distinctiveness
1. Generate diverse copying prompts (induction, IOI patterns) across many tokens
2. Run model, measure which tokens are correctly copied
3. For each token, compute its direction distinctiveness (from Exp 1)
4. Test correlation between distinctiveness and copy accuracy
5. Statistical test (Spearman correlation, logistic regression)

#### Experiment 4: Layer-wise Direction Tracking
1. For copying prompts, extract residual stream at each layer
2. Project onto W_U to get logit lens predictions
3. Track the "correct token rank" across layers
4. Identify at which layers copying heads write the token direction
5. Measure Direct Logit Attribution (DLA) per head per layer

### Baselines
- Random direction baseline for geometry analysis
- Non-copying heads as control for OV analysis
- Uniform copy probability as baseline for fidelity analysis

### Evaluation Metrics
- Cosine similarity distributions (mean, std, max, percentiles)
- Diagonal dominance ratio of OV matrices
- Copy accuracy (top-1 and top-5)
- Spearman correlation (distinctiveness vs. copy accuracy)
- Direct Logit Attribution values

### Statistical Analysis Plan
- Bootstrap confidence intervals for cosine similarity statistics
- Spearman rank correlation with p-values for distinctiveness-accuracy relationship
- Kolmogorov-Smirnov test comparing W_U geometry to random baseline
- Significance level: α = 0.05

## Expected Outcomes
- H1 supported: Token directions are unique but not orthogonal; structured superposition enables distinction despite overcomplete ratio
- H2 supported: Copying heads' OV matrices show strong diagonal dominance
- H3 partially supported: Correlation exists but is modulated by context and head composition
- H4 supported: Directions evolve through layers; logit lens works because late-layer residual stream aligns with W_U

## Timeline and Milestones
1. Environment setup & data loading: 10 min
2. Experiment 1 (geometry): 30 min
3. Experiment 2 (OV analysis): 30 min
4. Experiment 3 (fidelity correlation): 30 min
5. Experiment 4 (layer tracking): 30 min
6. Analysis & visualization: 20 min
7. Documentation: 20 min

## Potential Challenges
- Memory: Full 50K×50K cosine similarity matrix is ~10GB; will compute in batches
- Identifying copying heads: Will use literature and verify with activation patterns
- Multi-token words: Will focus on single-token words for cleaner signal
- Confounds in copy accuracy: Context effects, frequency effects

## Success Criteria
- Clear characterization of token direction geometry with comparison to random baseline
- Evidence for or against the "each token has its own direction" hypothesis
- Quantified relationship between direction distinctiveness and copying behavior
- Mechanistic explanation of how copying works given the constraints
