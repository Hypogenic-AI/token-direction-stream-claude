# Resources Catalog

## Summary
This document catalogs all resources gathered for the research project: **"Is every token its own direction in the residual stream?"**

The research investigates whether each token in a transformer's vocabulary has a unique direction in the residual stream, and how this structure enables mechanisms like token copying.

## Papers
Total papers downloaded: 23 PDFs (1 foundational paper is HTML-only)

| # | Title | Authors | Year | File | Key Relevance |
|---|-------|---------|------|------|--------------|
| 1 | Copy Suppression | McDougall et al. | 2023 | papers/2310.04625_copy_suppression.pdf | Uses unembedding dirs for token detection |
| 2 | Tuned Lens | Belrose et al. | 2023 | papers/2303.08112_tuned_lens.pdf | Token predictions at every layer |
| 3 | FF Layers Promote Vocab Concepts | Geva et al. | 2022 | papers/2203.14680_ff_promote_vocab_concepts.pdf | FFN updates via token directions |
| 4 | Word2Vec-style Arithmetic | Park et al. | 2023 | papers/2305.16130_word2vec_arithmetic.pdf | Tokens as stable directions |
| 5 | Mathematical Framework | Elhage et al. | 2021 | HTML only (transformer-circuits.pub) | QK/OV decomposition foundation |
| 6 | Induction Heads | Olsson et al. | 2022 | papers/2209.11895_induction_heads.pdf | Primary copying mechanism |
| 7 | Toy Models of Superposition | Elhage et al. | 2022 | papers/2209.10652_toy_models_superposition.pdf | Superposition theory |
| 8 | IOI Circuit | Wang et al. | 2022 | papers/2211.00593_ioi_circuit.pdf | Name mover heads use token dirs |
| 9 | Semantic Induction Heads | Ren et al. | 2024 | papers/2402.13055_semantic_induction_heads.pdf | Semantic copying via OV circuits |
| 10 | Competition of Mechanisms | Ortu et al. | 2024 | papers/2402.11655_competition_of_mechanisms.pdf | Copy vs. recall competition |
| 11-23 | Supporting papers | Various | 2021-2024 | See papers/README.md | Context and methodology |

See `papers/README.md` for detailed descriptions.

## Datasets
Total datasets prepared: 3 (model-based, no large file downloads needed)

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| GPT-2 Small weights | HuggingFace | 548MB | All experiments | Via TransformerLens | Downloaded on demand |
| Evaluation prompts | Custom | 128+8 examples | Copy mechanism testing | datasets/evaluation_prompts.json | IOI + induction prompts |
| Embedding geometry stats | Computed | Metadata | Baseline measurements | datasets/embedding_geometry_stats.json | Pre-computed statistics |

See `datasets/README.md` for detailed descriptions and loading instructions.

### Key Pre-computed Statistics (GPT-2 Small)
- Residual stream: 768 dimensions
- Vocabulary: 50,257 tokens (65.4x overcomplete)
- Mean cosine similarity between unembedding direction pairs: 0.004 (near-orthogonal on average)
- But std is 0.077 and max is 0.32—some token pairs have significant overlap
- Effective rank: 569 dims (90% variance), 726 dims (99% variance)

## Code Repositories
Total repositories cloned: 3

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| TransformerLens | github.com/TransformerLensOrg/TransformerLens | Primary mechanistic interpretability library | code/TransformerLens/ | Also pip-installed |
| ARENA 3.0 | github.com/callummcdougall/ARENA_3.0 | Reference implementations for mech interp exercises | code/ARENA_3.0/ | Educational resource |
| SAELens | github.com/jbloomAus/SAELens | Sparse autoencoder training and analysis | code/SAELens/ | For superposition analysis |

See `code/README.md` for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder service with diligent mode for 4 search queries covering: token directions, residual stream, induction heads, copying mechanisms, logit lens, superposition, and token embedding geometry.
2. Downloaded 23 PDFs from arXiv covering the core mechanistic interpretability literature.
3. Deep-read 5 most relevant papers via PDF chunking, with parallel reading agents.
4. Skimmed abstracts of all remaining papers.
5. Identified and cloned 3 key code repositories.
6. Pre-computed baseline statistics on GPT-2 embedding/unembedding geometry.

### Selection Criteria
- Papers directly studying token representations in residual streams
- Papers on copying mechanisms (induction heads, name movers, copy suppression)
- Papers on the geometry of transformer representations (superposition, directions)
- Papers providing tools or methods we can use (TransformerLens, tuned lens, SAEs)

### Challenges Encountered
- The "Mathematical Framework for Transformer Circuits" (Elhage et al., 2021) is HTML-only on transformer-circuits.pub; no PDF is available. ArXiv ID 2112.00791 is actually a different paper (Korbak et al.).
- The paper-finder returned many broadly relevant mechanistic interpretability papers but missed some targeted ones (e.g., specific copy suppression paper), requiring manual search.

### Gaps and Workarounds
- No existing paper directly and comprehensively studies whether ALL tokens have unique directions. This is the research gap we aim to fill.
- Most work focuses on specific token types (names, entities, factual nouns). The behavior for function words, punctuation, and rare tokens is unknown.

## Recommendations for Experiment Design

Based on gathered resources, we recommend:

1. **Primary model**: GPT-2 Small (most studied, rich literature for comparison)
   - Secondary: Pythia-70m (smaller, faster iteration), GPT-2 Medium (scaling check)

2. **Experiments to run**:
   - **Experiment 1: Token Direction Geometry**
     - Compute full pairwise cosine similarity matrix of W_U columns
     - Analyze effective rank, clustering, and whether semantically similar tokens have similar directions
     - Compare W_E rows vs. W_U columns vs. effective embeddings MLP0(W_E)
   - **Experiment 2: Copying Fidelity vs. Direction Distinctiveness**
     - For copying heads (identified from literature), measure how copy accuracy correlates with the distinctiveness of the source token's direction
     - Test on IOI prompts and induction prompts
   - **Experiment 3: Superposition Structure**
     - Use SAEs to decompose the residual stream and check if individual features correspond to tokens
     - Measure what fraction of tokens have "dedicated" SAE features vs. distributed representations
   - **Experiment 4: Layer-Dependent Directions**
     - Apply the logit lens and tuned lens at each layer during copying tasks
     - Track how the "copied token direction" evolves through the network

3. **Baseline methods**:
   - Random direction baseline (is the structure of W_U different from random?)
   - PCA of W_U to understand low-rank structure
   - Comparison with tied-embedding models (where W_E = W_U^T by construction)

4. **Evaluation metrics**:
   - Cosine similarity distributions (between token direction pairs)
   - Direct Logit Attribution for copying heads
   - Copy accuracy stratified by token direction properties
   - Effective dimensionality measures

5. **Code to adapt/reuse**:
   - TransformerLens for all model access and hooking
   - ARENA exercises for reference IOI and induction head implementations
   - SAELens for sparse autoencoder experiments
