# Literature Review: Is Every Token Its Own Direction in the Residual Stream?

## Research Area Overview

This research sits at the intersection of **mechanistic interpretability** and **transformer representation geometry**. The core question is whether each token in a model's vocabulary has a unique, identifiable direction in the residual stream—and if so, how this structure enables mechanisms like token copying. The residual stream is the central communication channel in transformers: a d-dimensional vector that is additively updated by each attention head and MLP layer. The final prediction is produced by projecting this vector through the unembedding matrix W_U, where each column defines the "direction" for a specific token.

A key tension motivates this research: GPT-2 Small has a 768-dimensional residual stream but a 50,257-token vocabulary (65.4x more tokens than dimensions). Tokens **cannot** all have orthogonal directions. Understanding how the model navigates this overcomplete representation—and still implements precise operations like copying specific tokens—is fundamental to mechanistic interpretability.

---

## Key Papers

### Paper 1: A Mathematical Framework for Transformer Circuits
- **Authors**: Elhage, Nanda, Olsson, et al. (Anthropic)
- **Year**: 2021
- **Source**: Transformer Circuits Thread (transformer-circuits.pub)
- **Key Contribution**: Foundational decomposition of transformer computation into interpretable circuits.
- **Methodology**: Mathematical analysis of attention-only transformers, decomposing each head into QK (query-key) and OV (output-value) circuits. The QK circuit determines what tokens to attend to; the OV circuit determines what information to write to the residual stream.
- **Key Findings for Our Research**:
  - The residual stream is a shared linear communication channel.
  - Each attention head reads from and writes to this stream via low-rank projections.
  - The product W_E^T · W_OV · W_U maps input token embeddings through an attention head to output token logits—this is a vocab×vocab matrix that can be interpreted as "if this head attends to token A, how much does it boost the logit for token B?"
  - **Copying heads** have OV circuits where W_E^T · W_OV · W_U ≈ Identity, meaning they copy the attended token's identity to the output.
  - This implicitly assumes tokens have meaningful directions: the embedding W_E and unembedding W_U define these directions.
- **Code Available**: TransformerLens library
- **Relevance**: Establishes the theoretical framework for understanding token directions as the rows of W_E / columns of W_U.

### Paper 2: In-context Learning and Induction Heads
- **Authors**: Olsson, Elhage, Nanda, et al. (Anthropic)
- **Year**: 2022
- **Source**: Transformer Circuits Thread
- **Key Contribution**: Discovery that induction heads ([A][B]...[A]→[B] pattern completion) constitute the primary mechanism for in-context learning.
- **Methodology**: Analysis of 34 transformers during training, 50,000+ attention head ablations.
- **Key Findings for Our Research**:
  - Induction heads implement copying via a two-head circuit: a "previous token head" writes the identity of the previous token into the residual stream, then an "induction head" uses this to find and copy the token that followed the current token's previous occurrence.
  - In larger models, induction heads perform "fuzzy" pattern matching ([A*][B*]...[A]→[B] where A*≈A), suggesting the mechanism works in a continuous direction space rather than exact token matching.
  - The copying mechanism relies on the OV circuit projecting the attended token's representation into a direction that boosts the corresponding logit—directly using the token-direction structure.
- **Relevance**: The primary mechanism by which models copy tokens, directly dependent on token directions.

### Paper 3: Copy Suppression: Comprehensively Understanding an Attention Head
- **Authors**: McDougall, Conmy, Rushing, McGrath, Neel Nanda
- **Year**: 2023
- **Source**: arXiv:2310.04625
- **Key Contribution**: Complete mechanistic explanation of a "negative head" (L10H7 in GPT-2 Small) that suppresses naive copying predictions.
- **Methodology**: Full circuit analysis of QK and OV circuits, validated on 80% of top-impact examples from OpenWebText.
- **Key Findings for Our Research**:
  - **Tokens as directions is the operational mechanism**: L10H7's QK circuit uses unembedding directions as queries—it detects what token is being predicted by checking alignment with W_U columns.
  - The QK matrix is W_U · W_QK · MLP0(W_E), a vocab×vocab matrix where diagonal elements dominate (95.72% of tokens), meaning: when predicting token T, the head attends to positions where T appeared.
  - The OV circuit outputs the **negative** of the unembedding direction, directly suppressing the token's logit.
  - **The "effective embedding"** MLP0(W_E) is the true token representation (not raw W_E). The direct path W_U · W_E creates a default self-prediction bias.
  - There is signal **perpendicular** to the unembedding direction that also matters for attention—the pure token-direction story is not complete.
- **Datasets Used**: OpenWebText
- **Relevance**: **Most directly relevant paper**. Provides strong evidence that the model uses unembedding directions as "token directions" in practice, while also identifying limitations.

### Paper 4: Eliciting Latent Predictions from Transformers with the Tuned Lens
- **Authors**: Belrose, Fry, Alamber, et al.
- **Year**: 2023
- **Source**: arXiv:2303.08112
- **Key Contribution**: Improved method for reading token predictions from intermediate residual stream states.
- **Methodology**: Learns per-layer affine translators to map intermediate hidden states into the final-layer representation space before applying the unembedding.
- **Key Findings for Our Research**:
  - The logit lens (directly applying W_U to intermediate states) works for GPT-2 but fails for many other architectures, revealing that **the relationship between residual stream vectors and token directions changes across layers** (representational drift).
  - The tuned lens shows that an affine transform suffices to recover token predictions at each layer—suggesting the underlying token-direction structure exists but in a layer-specific coordinate system.
  - Residual updates align with the negative gradient of loss, confirming the iterative-inference view.
  - **Effective rank analysis**: hidden states use fewer dimensions than available (consistent with our finding that 90% of W_U variance is in 569/768 dimensions).
  - **Implication**: Tokens do have directions in the residual stream, but these directions are not fixed across layers—they undergo systematic affine drift.
- **Relevance**: Shows that token directions exist but are not static; the unembedding matrix provides a "final-layer" coordinate system.

### Paper 5: Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space
- **Authors**: Geva, Caciularu, Wang, Goldberg
- **Year**: 2022
- **Source**: arXiv:2203.14680
- **Key Contribution**: Shows that FFN layers update predictions by additively promoting token-specific directions.
- **Methodology**: Decomposes FFN outputs into individual neuron contributions (sub-updates m_i · v_i), projects each into vocabulary space via the unembedding matrix.
- **Key Findings for Our Research**:
  - Each FFN neuron's value vector v_i, when projected through W_U, produces a ranking over tokens—this is the set of tokens that neuron "promotes."
  - **FFN layers work by promotion, not elimination**: tokens are predicted because sub-updates push the residual stream toward their unembedding directions.
  - The full FFN output is NOT interpretable when projected—only individual sub-updates are. This suggests tokens' directions interact in complex ways when superimposed.
  - **Three-stage prediction process**: early layers encode the current context, middle layers promote candidate tokens, late layers suppress incorrect ones.
  - The static ranking E · v_i is interpretable as "human-readable concepts" (e.g., sports terms, location words), showing that the unembedding directions capture semantic structure.
- **Relevance**: Strong evidence that the model uses token-specific directions (columns of W_U) as the operational target for FFN updates.

### Paper 6: Language Models Implement Simple Word2Vec-style Vector Arithmetic
- **Authors**: Park, Bai, Nanda
- **Year**: 2023
- **Source**: arXiv:2305.16130
- **Key Contribution**: Demonstrates that LMs implement relational reasoning via additive direction offsets in the residual stream, analogous to Word2Vec.
- **Methodology**: Extracts FFN output vectors from relational prompts (e.g., "Poland→Warsaw") and shows they transfer to other arguments of the same relation.
- **Key Findings for Our Research**:
  - **Tokens correspond to identifiable directions**: "Poland" and "China" occupy distinct, stable regions of residual stream space.
  - A single FFN output vector o_city, extracted during "Poland→Warsaw", when added to a residual stream representing "China", shifts it toward "Beijing." This is content-independent—it acts on whatever token direction is present.
  - **Three stages in residual stream**: Argument Formation (early layers encode the input token), Function Application (mid-late FFN abruptly shifts to the answer token), Saturation (stabilization).
  - Tokenization breaks this: multi-token words don't have clean single directions.
  - The offset vectors are **sparse in neuron space**: only 1-5 FFN neurons per layer contribute meaningfully to the relational offset.
- **Relevance**: Provides strong evidence for the token-direction hypothesis—the model treats token identity as a geometric direction that can be manipulated via linear operations.

### Paper 7: Toy Models of Superposition
- **Authors**: Elhage, Hume, Olsson, et al. (Anthropic)
- **Year**: 2022
- **Source**: arXiv:2209.10652
- **Key Contribution**: Demonstrates that neural networks store more features than dimensions via superposition, organized into geometric structures.
- **Key Findings for Our Research**:
  - The **linear representation hypothesis**: features are represented as directions in activation space.
  - When features are sparse, models can represent more features than dimensions (superposition), with interference as the cost.
  - Superposition organizes features into geometric structures (pentagons, tetrahedra, etc.).
  - **Direct implication**: With 50,257 tokens in a 768-dimensional space, tokens MUST be in superposition if each has a direction. The interference from superposition may explain why copying isn't always perfect.
  - Phase changes govern when superposition occurs vs. dedicated orthogonal representation.
- **Relevance**: Provides the theoretical framework for understanding how 50K+ tokens can each have a "direction" in a 768-dimensional space.

### Paper 8: Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small
- **Authors**: Wang, Variengien, Conmy, Shlegeris, Steinhardt
- **Year**: 2022
- **Source**: arXiv:2211.00593
- **Key Contribution**: Largest end-to-end circuit reverse-engineering in a natural language task. Identifies 26 attention heads in 7 classes implementing IOI.
- **Key Findings for Our Research**:
  - **Name Mover Heads** copy the indirect object's identity by writing its direction in the residual stream. This is the canonical example of token-direction-based copying.
  - **Backup Name Mover Heads** activate only when primary movers are ablated—showing redundancy in the direction-based copying mechanism.
  - **S-Inhibition Heads** write in the **opposite** direction of the subject, suppressing it. This demonstrates that token directions are used both positively (promoting) and negatively (suppressing).
  - The circuit uses the embedding space for projections to understand head behavior.

### Paper 9: Identifying Semantic Induction Heads to Understand In-Context Learning
- **Authors**: Ren, Guo, Yan, et al.
- **Year**: 2024
- **Source**: arXiv:2402.13055
- **Key Contribution**: Discovers "semantic induction heads" that go beyond simple token copying to encode semantic relationships.
- **Key Findings for Our Research**:
  - Beyond [A][B]...[A]→[B] copying, some heads implement [head]→[tail] based on semantic relations (e.g., "pen"→"writing" for Used-for).
  - The OV circuit xW_OV W_u projects into vocabulary space—when attending to a head entity, it raises logits for semantically related tail entities.
  - This shows that the "directions" in the residual stream encode not just token identity but semantic relationships between tokens.

### Paper 10: Competition of Mechanisms: Tracing How Language Models Handle Facts and Counterfactuals
- **Authors**: Ortu, Jin, Geiger, et al.
- **Year**: 2024
- **Source**: arXiv:2402.11655
- **Relevance**: Studies how factual recall and in-context copying compete. When context contradicts parametric knowledge, the model must choose between writing the "memorized" token direction vs. the "copied" token direction. Shows these are distinct mechanisms operating on the same residual stream.

---

## Common Methodologies

1. **Circuit Analysis** (QK/OV decomposition): Used in Papers 1, 2, 3, 8, 9. Decomposes attention heads into interpretable operations on token directions.
2. **Logit Lens / Tuned Lens**: Used in Papers 4, 5, 6. Projects intermediate residual stream states into vocabulary space using the unembedding matrix.
3. **Activation Patching / Ablation**: Used in Papers 2, 3, 8. Replaces activations to test causal importance of components.
4. **Vocabulary Projection of Components**: Used in Papers 3, 5, 6, 9. Projects internal vectors (FFN outputs, attention outputs) through W_U to interpret them as token distributions.

## Standard Baselines

- **GPT-2 Small** (124M params, d_model=768, 12 layers): The workhorse model for mechanistic interpretability.
- **Pythia family** (70M to 12B): Used for scaling analysis.
- **GPT-2 Medium** (355M): Used for relational reasoning analysis.

## Evaluation Metrics

- **Logit difference**: Difference between correct and incorrect token logits (used in IOI).
- **Loss recovered**: How much of the full model's performance a circuit recovers.
- **Cosine similarity**: Between residual stream vectors and token unembedding directions.
- **Direct Logit Attribution (DLA)**: Contribution of each component to the correct token's logit.

## Datasets in the Literature

- **OpenWebText**: Used for general evaluation of model behavior.
- **IOI dataset**: Synthetic sentences for indirect object identification (Papers 3, 8).
- **AGENDA**: Knowledge graph relations for semantic induction heads (Paper 9).
- **CounterFact**: Factual and counterfactual prompts (Paper 10).

## Gaps and Opportunities

1. **No systematic study of whether ALL tokens have unique directions**: Most work focuses on specific tokens (names, entities). Whether function words, punctuation, and rare tokens also have meaningful directions is unexplored.
2. **Superposition of token directions is not well characterized**: We know tokens must be in superposition (50K tokens, 768 dims), but the geometry of this superposition—and how it affects copying fidelity—is unstudied.
3. **Layer-dependent token directions**: The tuned lens shows directions drift across layers. How this affects copying mechanisms (which operate at specific layers) is unclear.
4. **Multi-token words**: The token-direction framework breaks down for multi-token words (Park et al., 2023). How copying works for these is an open question.
5. **The role of MLP0**: Copy suppression work shows MLP0(W_E) is the "effective embedding"—this transforms token directions before they enter the residual stream. The geometry of these effective embeddings vs. raw embeddings is understudied.

## Recommendations for Our Experiment

Based on this literature review:

- **Recommended models**: GPT-2 Small (primary, most studied), Pythia-70m/160m (for scaling), GPT-2 Medium (for larger model comparison)
- **Recommended datasets**: IOI prompts (for copying), custom induction prompts (for token repetition), OpenWebText sample (for naturalistic evaluation)
- **Recommended baselines**:
  - Cosine similarity distribution of all token pairs in W_U (characterize the geometry)
  - Effective rank of W_U and W_E
  - Compare copying fidelity vs. token direction distinctiveness
- **Recommended metrics**:
  - Cosine similarity between token embedding and unembedding directions
  - "Uniqueness score": how distinguishable each token's direction is from all others
  - Copy accuracy vs. token direction overlap
  - DLA (Direct Logit Attribution) for copying heads
- **Methodological considerations**:
  - Must account for superposition—tokens cannot all be orthogonal
  - Must use effective embeddings MLP0(W_E), not raw W_E
  - Must consider layer-dependent coordinate systems (tuned lens insight)
  - Single-token words will show cleaner results than multi-token words
