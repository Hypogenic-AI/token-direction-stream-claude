# Cloned Repositories

## Repo 1: TransformerLens
- **URL**: https://github.com/TransformerLensOrg/TransformerLens
- **Purpose**: Primary library for mechanistic interpretability of transformers. Provides `HookedTransformer` that allows hooking into any part of the forward pass. Essential for accessing residual stream states, attention patterns, and performing activation patching.
- **Location**: `code/TransformerLens/`
- **Key files**:
  - `transformer_lens/HookedTransformer.py` - Main model class
  - `transformer_lens/components.py` - Attention, MLP components with hooks
  - `Main_Demo.ipynb` - Comprehensive tutorial
  - `demos/` - Additional demonstration notebooks
- **Key capabilities for our research**:
  - Access `model.W_E` (embedding) and `model.W_U` (unembedding) matrices directly
  - Hook into residual stream at any layer to analyze token directions
  - Compute per-head direct logit attribution (DLA)
  - Run activation patching experiments
  - Load GPT-2, Pythia, and many other models
- **Notes**: Installed via pip as `transformer-lens`

## Repo 2: ARENA 3.0
- **URL**: https://github.com/callummcdougall/ARENA_3.0
- **Purpose**: Educational exercises for mechanistic interpretability. Contains detailed notebooks on induction heads, IOI circuits, superposition, and SAEs. Excellent reference implementations.
- **Location**: `code/ARENA_3.0/`
- **Key files for our research**:
  - `chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/` - Induction heads analysis
  - `chapter1_transformer_interp/exercises/part41_indirect_object_identification/` - IOI circuit with name movers
  - `chapter1_transformer_interp/exercises/part54_toy_models_of_superposition_and_saes/` - Superposition analysis
  - `chapter1_transformer_interp/exercises/part33_interp_with_saes/` - SAE-based interpretability
- **Notes**: Reference implementations, not direct dependencies

## Repo 3: SAELens
- **URL**: https://github.com/jbloomAus/SAELens
- **Purpose**: Library for training and analyzing Sparse Autoencoders (SAEs) on transformer activations. SAEs decompose the residual stream into interpretable features, potentially revealing the structure of token directions in superposition.
- **Location**: `code/SAELens/`
- **Key capabilities for our research**:
  - Train SAEs on residual stream activations to find interpretable directions
  - Load pre-trained SAEs from the SAE zoo
  - Analyze whether SAE features correspond to individual tokens
  - Understand how token identity is encoded in sparse features
- **Notes**: Useful for Phase 2 experiments on superposition structure
