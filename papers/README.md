# Downloaded Papers

## Core Papers (Deep Read)

1. **Copy Suppression: Comprehensively Understanding an Attention Head** (2310.04625)
   - Authors: McDougall, Conmy, Rushing, McGrath, Nanda (2023)
   - File: `2310.04625_copy_suppression.pdf`
   - Why relevant: Most directly relevant paper. Shows how L10H7 uses unembedding directions to detect and suppress copied tokens. Proves the model operationally uses token directions.

2. **Eliciting Latent Predictions from Transformers with the Tuned Lens** (2303.08112)
   - Authors: Belrose et al. (2023)
   - File: `2303.08112_tuned_lens.pdf`
   - Why relevant: Shows token predictions exist at every layer via directions, but these directions undergo representational drift across layers.

3. **Transformer FF Layers Build Predictions by Promoting Concepts in Vocabulary Space** (2203.14680)
   - Authors: Geva, Caciularu, Wang, Goldberg (2022)
   - File: `2203.14680_ff_promote_vocab_concepts.pdf`
   - Why relevant: FFN layers update residual stream by promoting token-specific directions. Shows token directions are the operational target for predictions.

4. **Language Models Implement Simple Word2Vec-style Vector Arithmetic** (2305.16130)
   - Authors: Park, Bai, Nanda (2023)
   - File: `2305.16130_word2vec_arithmetic.pdf`
   - Why relevant: Tokens correspond to stable directions in residual stream space. Relational offsets act on these directions linearly.

## Foundational Papers (Abstract/Skim)

5. **A Mathematical Framework for Transformer Circuits** - Elhage et al. (2021)
   - Source: transformer-circuits.pub (HTML only, no PDF available)
   - Why relevant: Foundational framework for QK/OV decomposition and the residual stream.

6. **In-context Learning and Induction Heads** (2209.11895)
   - Authors: Olsson, Elhage, Nanda et al. (2022)
   - File: `2209.11895_induction_heads.pdf`
   - Why relevant: Induction heads are the primary copying mechanism, operating on token directions.

7. **Toy Models of Superposition** (2209.10652)
   - Authors: Elhage et al. (2022)
   - File: `2209.10652_toy_models_superposition.pdf`
   - Why relevant: Explains how more features (tokens) than dimensions can coexist via superposition.

8. **Interpretability in the Wild: IOI Circuit** (2211.00593)
   - Authors: Wang et al. (2022)
   - File: `2211.00593_ioi_circuit.pdf`
   - Why relevant: Name Mover Heads copy tokens by writing their unembedding direction.

9. **Identifying Semantic Induction Heads** (2402.13055)
   - Authors: Ren et al. (2024)
   - File: `2402.13055_semantic_induction_heads.pdf`
   - Why relevant: Extends copying to semantic relationships using OV circuits and unembedding projections.

## Supporting Papers

10. **Transformer Feed-Forward Layers Are Key-Value Memories** (2012.14913)
    - Authors: Geva et al. (2021)
    - File: `2012.14913_ff_key_value_memories.pdf`

11. **Softmax Linear Units** (2205.05526)
    - Authors: Elhage et al. (2022)
    - File: `2205.05526_softmax_linear_units.pdf`

12. **Towards Monosemanticity** (2309.08600)
    - Authors: Bricken et al. (2023)
    - File: `2309.08600_towards_monosemanticity.pdf`

13. **Scaling Monosemanticity** (2406.04093)
    - Authors: Templeton et al. (2024)
    - File: `2406.04093_scaling_monosemanticity.pdf`

14. **ACDC: Towards Automated Circuit Discovery** (2304.14997)
    - Authors: Conmy et al. (2023)
    - File: `2304.14997_acdc_circuit_discovery.pdf`

15. **How does GPT-2 compute greater-than?** (2305.00586)
    - Authors: Hanna et al. (2023)
    - File: `2305.00586_gpt2_greater_than.pdf`

16. **The Hydra Effect: Emergent Self-repair** (2307.15771)
    - Authors: McGrath et al. (2023)
    - File: `2307.15771_hydra_effect.pdf`

17. **Patchscopes** (2401.06102)
    - Authors: Ghandeharioun et al. (2024)
    - File: `2401.06102_patchscopes.pdf`

18. **Do LLamas Work in English?** (2402.10588)
    - Authors: Wendler et al. (2024)
    - File: `2402.10588_latent_language.pdf`

19. **Competition of Mechanisms** (2402.11655)
    - Authors: Ortu et al. (2024)
    - File: `2402.11655_competition_of_mechanisms.pdf`

20. **Interpreting Key Mechanisms of Factual Recall** (2403.19129)
    - Authors: Lv et al. (2024)
    - File: `2403.19129_factual_recall_mechanisms.pdf`

21. **Sparse Feature Circuits** (2403.19647)
    - Authors: Marks et al. (2024)
    - File: `2403.19647_sparse_feature_circuits.pdf`

22. **What Needs to Go Right for an Induction Head** (2404.07129)
    - Authors: Edelman et al. (2024)
    - File: `2404.07129_induction_head_formation.pdf`

23. **Residual Stream Analysis with Multi-Layer SAEs** (2409.04185)
    - File: `2409.04185_residual_stream_multilayer_sae.pdf`

24. **Spectral Filters, Dark Signals, and Attention Sinks** (2410.01605)
    - File: `2410.01605_spectral_filters_dark_signals.pdf`
