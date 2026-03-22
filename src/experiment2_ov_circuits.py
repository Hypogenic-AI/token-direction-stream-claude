"""Experiment 2: Copying Head OV Circuit Analysis.

Analyzes whether copying heads in GPT-2 Small map token directions to themselves
by computing W_E^T · W_OV · W_U and checking diagonal dominance.
"""

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

import transformer_lens

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"

# Known heads from literature:
# Induction heads: L5H1, L5H5, L6H9, L7H2, L7H10 (from induction heads paper)
# Name movers (IOI): L9H9, L10H0, L9H6 (from IOI circuit paper)
# Copy suppression: L10H7 (negative copying, from copy suppression paper)
COPYING_HEADS = [(5, 1), (5, 5), (6, 9), (7, 2), (7, 10), (9, 9), (10, 0), (9, 6)]
COPY_SUPPRESSION_HEADS = [(10, 7)]
CONTROL_HEADS = [(0, 0), (0, 5), (1, 3), (3, 7), (11, 5)]  # Random non-copying heads


def compute_ov_matrix(model, layer, head, subset_size=2000):
    """Compute W_E^T @ W_OV @ W_U for a given head.

    Returns the vocab×vocab matrix (or a subset) that shows:
    "if this head attends to token i, how much does it boost the logit for token j?"
    """
    W_E = model.W_E.detach()  # [d_vocab, d_model]
    W_U = model.W_U.detach()  # [d_model, d_vocab]
    W_V = model.W_V[layer, head].detach()  # [d_model, d_head]
    W_O = model.W_O[layer, head].detach()  # [d_head, d_model]

    # OV circuit: W_V @ W_O maps d_model -> d_model
    W_OV = W_V @ W_O  # [d_model, d_model]

    # Full circuit: W_E @ W_OV @ W_U = [d_vocab, d_vocab]
    # This is too large to compute fully, so we'll compute key statistics

    # For diagonal dominance, we need diag(W_E @ W_OV @ W_U)
    # diag_i = W_E[i] @ W_OV @ W_U[:, i]
    d_vocab = W_E.shape[0]

    # Compute the full transformed embeddings
    transformed = W_E @ W_OV  # [d_vocab, d_model]

    # Diagonal elements: for each token, how much does attending to it boost its own logit
    diag = (transformed * W_U.T).sum(dim=1).cpu().numpy()  # [d_vocab]

    # For a subset, compute the full row to get off-diagonal statistics
    subset_indices = np.random.choice(d_vocab, min(subset_size, d_vocab), replace=False)
    subset_indices.sort()

    # Compute full rows for subset
    subset_transformed = transformed[subset_indices]  # [subset, d_model]
    subset_full = (subset_transformed @ W_U).cpu().numpy()  # [subset, d_vocab]

    # Diagonal dominance metrics
    subset_diags = np.array([subset_full[k, subset_indices[k]] for k in range(len(subset_indices))])
    # For each row, what rank is the diagonal element?
    ranks = []
    for k in range(len(subset_indices)):
        row = subset_full[k]
        rank = (row > row[subset_indices[k]]).sum()
        ranks.append(int(rank))

    # Mean of max off-diagonal for each row
    off_diag_maxes = []
    for k in range(len(subset_indices)):
        row = subset_full[k].copy()
        row[subset_indices[k]] = -1e9
        off_diag_maxes.append(float(np.max(row)))

    return {
        "mean_diagonal": float(np.mean(diag)),
        "std_diagonal": float(np.std(diag)),
        "frac_positive_diag": float(np.mean(diag > 0)),
        "mean_diag_rank": float(np.mean(ranks)),
        "median_diag_rank": float(np.median(ranks)),
        "frac_rank_1": float(np.mean(np.array(ranks) == 0)),  # rank 0 = highest
        "frac_rank_top10": float(np.mean(np.array(ranks) < 10)),
        "mean_diag_minus_max_offdiag": float(np.mean(subset_diags - np.array(off_diag_maxes))),
        "diag_values_sample": diag[:100].tolist(),
    }


def analyze_all_heads(model):
    """Analyze OV circuits for copying, suppression, and control heads."""
    all_results = {}

    print("\nAnalyzing COPYING heads...")
    for layer, head in COPYING_HEADS:
        print(f"  L{layer}H{head}...", end=" ")
        result = compute_ov_matrix(model, layer, head)
        result["type"] = "copying"
        all_results[f"L{layer}H{head}"] = result
        print(f"mean_diag={result['mean_diagonal']:.3f}, "
              f"frac_rank1={result['frac_rank_1']:.3f}")

    print("\nAnalyzing COPY SUPPRESSION heads...")
    for layer, head in COPY_SUPPRESSION_HEADS:
        print(f"  L{layer}H{head}...", end=" ")
        result = compute_ov_matrix(model, layer, head)
        result["type"] = "copy_suppression"
        all_results[f"L{layer}H{head}"] = result
        print(f"mean_diag={result['mean_diagonal']:.3f}, "
              f"frac_rank1={result['frac_rank_1']:.3f}")

    print("\nAnalyzing CONTROL heads (non-copying)...")
    for layer, head in CONTROL_HEADS:
        print(f"  L{layer}H{head}...", end=" ")
        result = compute_ov_matrix(model, layer, head)
        result["type"] = "control"
        all_results[f"L{layer}H{head}"] = result
        print(f"mean_diag={result['mean_diagonal']:.3f}, "
              f"frac_rank1={result['frac_rank_1']:.3f}")

    return all_results


def plot_ov_comparison(results):
    """Plot comparison of OV circuit properties across head types."""
    types = {"copying": [], "copy_suppression": [], "control": []}
    for head_name, data in results.items():
        types[data["type"]].append((head_name, data))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Plot 1: Mean diagonal value
    for head_type, color in [("copying", "steelblue"), ("copy_suppression", "coral"), ("control", "gray")]:
        names = [h[0] for h in types[head_type]]
        vals = [h[1]["mean_diagonal"] for h in types[head_type]]
        axes[0].barh(names, vals, color=color, alpha=0.8, label=head_type)
    axes[0].set_xlabel("Mean Diagonal Value (W_E^T W_OV W_U)")
    axes[0].set_title("Diagonal = Self-Boosting")
    axes[0].legend()
    axes[0].axvline(0, color="black", linestyle="-", linewidth=0.5)

    # Plot 2: Fraction of tokens where diagonal is rank 1
    for head_type, color in [("copying", "steelblue"), ("copy_suppression", "coral"), ("control", "gray")]:
        names = [h[0] for h in types[head_type]]
        vals = [h[1]["frac_rank_1"] for h in types[head_type]]
        axes[1].barh(names, vals, color=color, alpha=0.8)
    axes[1].set_xlabel("Fraction: Diagonal is Highest")
    axes[1].set_title("Self-Token Rank = 1")

    # Plot 3: Diagonal minus max off-diagonal
    for head_type, color in [("copying", "steelblue"), ("copy_suppression", "coral"), ("control", "gray")]:
        names = [h[0] for h in types[head_type]]
        vals = [h[1]["mean_diag_minus_max_offdiag"] for h in types[head_type]]
        axes[2].barh(names, vals, color=color, alpha=0.8)
    axes[2].set_xlabel("Mean (Diagonal - Max Off-diagonal)")
    axes[2].set_title("Diagonal Margin")
    axes[2].axvline(0, color="black", linestyle="-", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_ov_circuit_comparison.png", dpi=150)
    plt.close()


def compute_full_ov_heatmap(model, layer, head, token_indices, tokenizer):
    """Compute and plot OV matrix for a small set of tokens."""
    W_E = model.W_E.detach()
    W_U = model.W_U.detach()
    W_V = model.W_V[layer, head].detach()
    W_O = model.W_O[layer, head].detach()
    W_OV = W_V @ W_O

    subset_E = W_E[token_indices]  # [n, d_model]
    subset_transformed = subset_E @ W_OV  # [n, d_model]
    subset_logits = (subset_transformed @ W_U[:, token_indices]).cpu().numpy()  # [n, n]

    labels = [tokenizer.decode([idx]).strip() for idx in token_indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(subset_logits, cmap="RdBu_r", aspect="auto",
                   vmin=-np.abs(subset_logits).max(), vmax=np.abs(subset_logits).max())
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Output Token (logit boosted)")
    ax.set_ylabel("Attended Token (source)")
    ax.set_title(f"OV Matrix: L{layer}H{head}\n(attending to row token → boosting column token logit)")
    plt.colorbar(im, ax=ax, label="Logit contribution")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"exp2_ov_heatmap_L{layer}H{head}.png", dpi=150)
    plt.close()

    return subset_logits


def main():
    print("=" * 60)
    print("EXPERIMENT 2: Copying Head OV Circuit Analysis")
    print("=" * 60)

    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cuda:0")

    # Analyze all heads
    results = analyze_all_heads(model)

    # Save results
    with open(RESULTS_DIR / "data" / "exp2_ov_circuits.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot comparison
    plot_ov_comparison(results)

    # Create heatmap for a good copying head with common tokens
    tokenizer = model.tokenizer
    # Select diverse single-token words
    test_tokens = [" the", " a", " is", " and", " of", " to", " in", " that",
                   " it", " for", " was", " on", " are", " he", " she", " they",
                   " Alice", " Bob", " John", " Mary"]
    token_indices = [tokenizer.encode(t)[0] for t in test_tokens if len(tokenizer.encode(t)) == 1]
    token_indices = token_indices[:15]  # Limit for readability

    print(f"\nCreating OV heatmap for L9H9 (name mover) with {len(token_indices)} tokens...")
    compute_full_ov_heatmap(model, 9, 9, token_indices, tokenizer)
    print("Creating OV heatmap for L5H1 (induction head)...")
    compute_full_ov_heatmap(model, 5, 1, token_indices, tokenizer)

    print("\n" + "=" * 60)
    print("Experiment 2 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
