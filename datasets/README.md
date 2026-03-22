# Datasets

This directory contains datasets and model statistics for the research project:
**"Is every token its own direction in the residual stream?"**

## Dataset 1: GPT-2 Model Information

### Overview
- **Source**: HuggingFace / TransformerLens (`gpt2`)
- **Format**: JSON metadata files
- **Purpose**: Model architecture parameters and embedding geometry statistics

### Files
- `model_info.json` - GPT-2 small architecture parameters
- `embedding_geometry_stats.json` - Statistics on token direction geometry (cosine similarities, effective rank)
- `evaluation_prompts.json` - IOI and induction-style prompts for testing copying mechanisms

### Key Statistics (GPT-2 Small)
- Residual stream dimension: 768
- Vocabulary size: 50,257
- Ratio vocab/d_model: 65.4x (far more tokens than dimensions)
- Mean cosine similarity between random unembedding direction pairs: 0.004 (near-orthogonal on average)
- Effective rank (90% variance): 569/768 dimensions
- Effective rank (99% variance): 726/768 dimensions

### Loading the Model

```python
import transformer_lens as tl
model = tl.HookedTransformer.from_pretrained('gpt2', device='cpu')

# Access embedding and unembedding matrices
W_E = model.W_E  # [vocab, d_model] - token embeddings
W_U = model.W_U  # [d_model, vocab] - unembedding (token directions)
```

## Dataset 2: Evaluation Prompts

### Overview
- **Source**: Custom-generated
- **Format**: JSON
- **Purpose**: Testing copy mechanisms, induction heads, and token direction selection

### Types
1. **IOI prompts** (128 examples): Indirect Object Identification task for testing name-copying circuits
2. **Induction prompts** (8 examples): Simple token repetition patterns for testing induction heads

## Additional Models for Experiments

The following models can be loaded via TransformerLens for comparative analysis:

```python
# Pythia family (different sizes, same tokenizer)
model = tl.HookedTransformer.from_pretrained('pythia-70m')
model = tl.HookedTransformer.from_pretrained('pythia-160m')
model = tl.HookedTransformer.from_pretrained('pythia-410m')

# GPT-2 family
model = tl.HookedTransformer.from_pretrained('gpt2')        # 124M params
model = tl.HookedTransformer.from_pretrained('gpt2-medium')  # 355M params
model = tl.HookedTransformer.from_pretrained('gpt2-large')   # 774M params
```

## Notes
- Models are downloaded on-demand by TransformerLens (cached in ~/.cache)
- No large dataset files need to be pre-downloaded
- The primary "dataset" for this research is the model weights themselves
- OpenWebText or The Pile can be used for naturalistic evaluation if needed
