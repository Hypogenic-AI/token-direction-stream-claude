# Is Every Token Its Own Direction in the Residual Stream?

An empirical investigation into whether each token in a transformer's vocabulary has a unique direction in the residual stream, and how this structure enables copying mechanisms.

## Key Findings

- **Yes, each token has a distinguishable direction** defined by the unembedding matrix W_U, organized in structured superposition (50,257 tokens in 768 dimensions)
- **Copying heads work via token directions**: OV circuits of name mover and induction heads project attended tokens toward their unembedding directions (strongest head L10H0: diagonal = 4.89)
- **Copying requires multi-head composition**: No single head achieves reliable copying alone; the model composes 3-5 heads across layers 9-10
- **Token direction uniqueness weakly predicts copy fidelity**: More unique tokens are copied slightly better (r=-0.068, p=0.031), but the attention mechanism is the primary bottleneck
- **Token directions are written at specific layers**: The logit lens shows the target token's direction appears abruptly at layers 9-10, not throughout processing

## Project Structure

```
├── REPORT.md                    # Full research report with all results
├── planning.md                  # Research plan and methodology
├── literature_review.md         # Comprehensive literature review
├── resources.md                 # Catalog of datasets, papers, code
├── src/
│   ├── experiment1_geometry.py      # Token direction geometry analysis
│   ├── experiment2_ov_circuits.py   # Copying head OV circuit analysis
│   ├── experiment3_copy_fidelity.py # Copy fidelity vs uniqueness (IOI)
│   ├── experiment3b_improved_induction.py # Improved induction copy test
│   └── experiment4_layer_tracking.py    # Logit lens & DLA analysis
├── results/
│   ├── data/                    # JSON results from all experiments
│   └── plots/                   # All generated figures (14 plots)
├── datasets/                    # Evaluation prompts, pre-computed stats
├── papers/                      # 23 reference papers (PDFs)
└── code/                        # TransformerLens, ARENA, SAELens repos
```

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv add torch transformer-lens numpy scipy matplotlib seaborn tqdm einops jaxtyping "transformers<5"

# Run experiments (each uses one GPU)
CUDA_VISIBLE_DEVICES=0 python src/experiment1_geometry.py
CUDA_VISIBLE_DEVICES=1 python src/experiment2_ov_circuits.py
CUDA_VISIBLE_DEVICES=2 python src/experiment3b_improved_induction.py
CUDA_VISIBLE_DEVICES=3 python src/experiment4_layer_tracking.py
```

Requires: Python 3.10+, CUDA GPU (tested on RTX A6000 49GB). Seed: 42.

See [REPORT.md](REPORT.md) for full analysis and results.
