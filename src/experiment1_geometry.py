"""Experiment 1: Token Direction Geometry in GPT-2 Small.

Analyzes whether each token has a unique direction in the residual stream
by examining the unembedding matrix W_U and embedding matrix W_E.
"""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy import stats
from tqdm import tqdm

import transformer_lens

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"


def load_model():
    """Load GPT-2 Small via TransformerLens."""
    print("Loading GPT-2 Small...")
    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cuda:0")
    print(f"Model loaded. d_model={model.cfg.d_model}, n_vocab={model.cfg.d_vocab}")
    return model


def analyze_unembedding_geometry(model):
    """Analyze the geometry of unembedding directions (columns of W_U)."""
    W_U = model.W_U.detach()  # [d_model, d_vocab]
    d_model, d_vocab = W_U.shape
    print(f"\nW_U shape: {W_U.shape} ({d_vocab} tokens in {d_model} dims)")

    # Normalize columns to get unit directions
    W_U_norm = W_U / W_U.norm(dim=0, keepdim=True)  # [d_model, d_vocab]

    # Compute pairwise cosine similarities in batches
    print("Computing pairwise cosine similarities (batched)...")
    batch_size = 5000
    all_cos_sims = []
    for i in tqdm(range(0, d_vocab, batch_size)):
        end_i = min(i + batch_size, d_vocab)
        batch = W_U_norm[:, i:end_i]  # [d_model, batch]
        # Compute similarities with all tokens after this batch to avoid duplicates
        for j in range(i, d_vocab, batch_size):
            end_j = min(j + batch_size, d_vocab)
            other = W_U_norm[:, j:end_j]
            sims = (batch.T @ other).cpu().numpy()  # [batch, other_batch]
            if i == j:
                # Only take upper triangle (excluding diagonal)
                mask = np.triu(np.ones_like(sims, dtype=bool), k=1)
                all_cos_sims.append(sims[mask])
            else:
                all_cos_sims.append(sims.ravel())

    cos_sims = np.concatenate(all_cos_sims)
    print(f"Total pairs: {len(cos_sims):,}")

    results = {
        "mean": float(np.mean(cos_sims)),
        "std": float(np.std(cos_sims)),
        "min": float(np.min(cos_sims)),
        "max": float(np.max(cos_sims)),
        "median": float(np.median(cos_sims)),
        "p5": float(np.percentile(cos_sims, 5)),
        "p95": float(np.percentile(cos_sims, 95)),
        "p99": float(np.percentile(cos_sims, 99)),
        "frac_above_0.1": float(np.mean(cos_sims > 0.1)),
        "frac_above_0.2": float(np.mean(cos_sims > 0.2)),
        "frac_above_0.3": float(np.mean(cos_sims > 0.3)),
    }
    print(f"Cosine similarity stats: mean={results['mean']:.4f}, std={results['std']:.4f}, "
          f"max={results['max']:.4f}, min={results['min']:.4f}")

    # Random baseline: cosine similarity of random unit vectors in 768d
    print("Computing random baseline...")
    n_random = 50257
    rand_vecs = torch.randn(d_model, n_random, device="cuda:0")
    rand_vecs = rand_vecs / rand_vecs.norm(dim=0, keepdim=True)
    # Sample ~1M pairs for comparison
    n_sample = 1_000_000
    idx1 = np.random.randint(0, n_random, n_sample)
    idx2 = np.random.randint(0, n_random, n_sample)
    mask = idx1 != idx2
    idx1, idx2 = idx1[mask], idx2[mask]
    rand_sims = (rand_vecs[:, idx1] * rand_vecs[:, idx2]).sum(dim=0).cpu().numpy()
    results["random_mean"] = float(np.mean(rand_sims))
    results["random_std"] = float(np.std(rand_sims))
    results["random_max"] = float(np.max(rand_sims))
    print(f"Random baseline: mean={results['random_mean']:.4f}, std={results['random_std']:.4f}")

    # KS test comparing W_U to random
    ks_stat, ks_p = stats.ks_2samp(
        np.random.choice(cos_sims, min(100000, len(cos_sims)), replace=False),
        rand_sims[:100000]
    )
    results["ks_stat"] = float(ks_stat)
    results["ks_pvalue"] = float(ks_p)
    print(f"KS test vs random: stat={ks_stat:.4f}, p={ks_p:.2e}")

    # Plot distribution
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    # Subsample for plotting
    plot_sims = np.random.choice(cos_sims, min(500000, len(cos_sims)), replace=False)
    ax.hist(plot_sims, bins=200, density=True, alpha=0.7, label="W_U token pairs", color="steelblue")
    ax.hist(rand_sims[:500000], bins=200, density=True, alpha=0.5, label="Random 768d vectors", color="coral")
    ax.set_xlabel("Cosine Similarity", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Pairwise Cosine Similarity: Token Unembedding Directions vs Random", fontsize=13)
    ax.legend(fontsize=11)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_cosine_similarity_dist.png", dpi=150)
    plt.close()

    return results, cos_sims, W_U_norm


def analyze_per_token_uniqueness(model, W_U_norm):
    """Compute per-token uniqueness: how distinguishable is each token's direction?"""
    d_model, d_vocab = W_U_norm.shape
    tokenizer = model.tokenizer

    print("\nComputing per-token max cosine similarity (uniqueness)...")
    # For each token, find max cosine sim with any other token
    max_sims = []
    batch_size = 1000
    for i in tqdm(range(0, d_vocab, batch_size)):
        end_i = min(i + batch_size, d_vocab)
        batch = W_U_norm[:, i:end_i]  # [d_model, batch]
        sims = (batch.T @ W_U_norm).cpu().numpy()  # [batch, d_vocab]
        # Zero out self-similarity
        for k in range(end_i - i):
            sims[k, i + k] = -2.0
        max_sims.append(np.max(sims, axis=1))
    max_sims = np.concatenate(max_sims)

    # Uniqueness = 1 - max_sim (higher = more unique)
    uniqueness = 1.0 - max_sims

    # Categorize tokens
    categories = {}
    for idx in range(d_vocab):
        tok = tokenizer.decode([idx])
        if tok.strip().isdigit():
            categories.setdefault("digits", []).append(idx)
        elif tok.strip().isalpha() and len(tok.strip()) == 1:
            categories.setdefault("single_letters", []).append(idx)
        elif tok.strip() in ".,;:!?-()[]{}\"'":
            categories.setdefault("punctuation", []).append(idx)
        elif tok.startswith(" ") and tok.strip().isalpha():
            categories.setdefault("common_words", []).append(idx)

    # Most and least unique tokens
    sorted_idx = np.argsort(uniqueness)
    least_unique = [(int(sorted_idx[i]), tokenizer.decode([sorted_idx[i]]),
                     float(uniqueness[sorted_idx[i]])) for i in range(20)]
    most_unique = [(int(sorted_idx[-i-1]), tokenizer.decode([sorted_idx[-i-1]]),
                    float(uniqueness[sorted_idx[-i-1]])) for i in range(20)]

    results = {
        "mean_uniqueness": float(np.mean(uniqueness)),
        "std_uniqueness": float(np.std(uniqueness)),
        "min_uniqueness": float(np.min(uniqueness)),
        "max_uniqueness": float(np.max(uniqueness)),
        "least_unique_tokens": least_unique,
        "most_unique_tokens": most_unique,
        "category_stats": {}
    }

    for cat, indices in categories.items():
        cat_uniq = uniqueness[indices]
        results["category_stats"][cat] = {
            "count": len(indices),
            "mean": float(np.mean(cat_uniq)),
            "std": float(np.std(cat_uniq)),
        }

    print(f"Uniqueness: mean={results['mean_uniqueness']:.4f}, "
          f"min={results['min_uniqueness']:.4f}, max={results['max_uniqueness']:.4f}")
    print(f"\nLeast unique tokens (most similar to another token):")
    for idx, tok, uniq in least_unique[:10]:
        print(f"  {repr(tok):20s} uniqueness={uniq:.4f}")
    print(f"\nMost unique tokens:")
    for idx, tok, uniq in most_unique[:10]:
        print(f"  {repr(tok):20s} uniqueness={uniq:.4f}")

    # Plot uniqueness distribution
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(uniqueness, bins=100, density=True, color="steelblue", alpha=0.8)
    ax.set_xlabel("Uniqueness Score (1 - max cosine sim to any other token)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Distribution of Token Direction Uniqueness (GPT-2 Small W_U)", fontsize=13)
    for cat, indices in categories.items():
        cat_mean = np.mean(uniqueness[indices])
        ax.axvline(cat_mean, linestyle="--", label=f"{cat} mean={cat_mean:.3f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_uniqueness_distribution.png", dpi=150)
    plt.close()

    return results, uniqueness


def analyze_svd(model):
    """SVD analysis of W_U and W_E."""
    W_U = model.W_U.detach().cpu().numpy()  # [d_model, d_vocab]
    W_E = model.W_E.detach().cpu().numpy()  # [d_vocab, d_model]

    print("\nSVD analysis of W_U...")
    U_u, S_u, Vt_u = np.linalg.svd(W_U, full_matrices=False)
    cum_var_u = np.cumsum(S_u**2) / np.sum(S_u**2)

    print("SVD analysis of W_E...")
    U_e, S_e, Vt_e = np.linalg.svd(W_E, full_matrices=False)
    cum_var_e = np.cumsum(S_e**2) / np.sum(S_e**2)

    # Alignment between W_E and W_U
    # W_U is [d_model, d_vocab], SVD gives U=[d_model,d_model], S=[d_model], Vt=[d_model,d_vocab]
    # W_E is [d_vocab, d_model], SVD gives U=[d_vocab,d_model], S=[d_model], Vt=[d_model,d_model]
    # Compare left singular vectors of W_U (U_u) with right singular vectors of W_E (Vt_e)
    # Both are [d_model, d_model] - they describe the same d_model-dimensional space
    alignment = np.abs(np.sum(U_u[:, :50] * Vt_e[:50].T, axis=0))

    results = {
        "W_U_effective_rank_90": int(np.searchsorted(cum_var_u, 0.9) + 1),
        "W_U_effective_rank_99": int(np.searchsorted(cum_var_u, 0.99) + 1),
        "W_E_effective_rank_90": int(np.searchsorted(cum_var_e, 0.9) + 1),
        "W_E_effective_rank_99": int(np.searchsorted(cum_var_e, 0.99) + 1),
        "top_10_sv_U": S_u[:10].tolist(),
        "top_10_sv_E": S_e[:10].tolist(),
        "WE_WU_subspace_alignment_top50": float(np.mean(alignment)),
    }

    print(f"W_U effective rank: 90%={results['W_U_effective_rank_90']}, 99%={results['W_U_effective_rank_99']}")
    print(f"W_E effective rank: 90%={results['W_E_effective_rank_90']}, 99%={results['W_E_effective_rank_99']}")

    # Plot singular value spectrum
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(S_u[:200], label="W_U", color="steelblue")
    axes[0].plot(S_e[:200], label="W_E", color="coral")
    axes[0].set_xlabel("Singular Value Index")
    axes[0].set_ylabel("Singular Value")
    axes[0].set_title("Singular Value Spectrum")
    axes[0].legend()

    axes[1].plot(cum_var_u, label="W_U", color="steelblue")
    axes[1].plot(cum_var_e, label="W_E", color="coral")
    axes[1].axhline(0.9, color="gray", linestyle="--", alpha=0.5, label="90%")
    axes[1].axhline(0.99, color="gray", linestyle=":", alpha=0.5, label="99%")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance Explained")
    axes[1].set_title("Cumulative Variance Explained")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_svd_analysis.png", dpi=150)
    plt.close()

    return results


def analyze_embedding_vs_unembedding(model):
    """Compare W_E (embedding) with W_U (unembedding) directions."""
    W_U = model.W_U.detach()  # [d_model, d_vocab]
    W_E = model.W_E.detach()  # [d_vocab, d_model]

    # Normalize
    W_U_norm = W_U / W_U.norm(dim=0, keepdim=True)
    W_E_norm = W_E / W_E.norm(dim=1, keepdim=True)  # [d_vocab, d_model]

    # Per-token alignment: cosine similarity between W_E[i] and W_U[:, i]
    alignment = (W_E_norm @ W_U_norm).diag().cpu().numpy()  # Should be [d_vocab]

    results = {
        "mean_WE_WU_alignment": float(np.mean(alignment)),
        "std_WE_WU_alignment": float(np.std(alignment)),
        "min_WE_WU_alignment": float(np.min(alignment)),
        "max_WE_WU_alignment": float(np.max(alignment)),
        "frac_positive": float(np.mean(alignment > 0)),
    }
    print(f"\nW_E vs W_U per-token alignment: mean={results['mean_WE_WU_alignment']:.4f}, "
          f"std={results['std_WE_WU_alignment']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(alignment, bins=100, density=True, color="steelblue", alpha=0.8)
    ax.set_xlabel("Cosine Similarity (W_E[i] · W_U[:, i])")
    ax.set_ylabel("Density")
    ax.set_title("Alignment Between Embedding and Unembedding Directions Per Token")
    ax.axvline(np.mean(alignment), color="red", linestyle="--", label=f"Mean={np.mean(alignment):.3f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_embedding_unembedding_alignment.png", dpi=150)
    plt.close()

    return results


def main():
    print("=" * 60)
    print("EXPERIMENT 1: Token Direction Geometry")
    print("=" * 60)
    print(f"\nPython: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"TransformerLens: {getattr(transformer_lens, '__version__', 'unknown')}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_model()

    # Run analyses
    geom_results, cos_sims, W_U_norm = analyze_unembedding_geometry(model)
    uniq_results, uniqueness = analyze_per_token_uniqueness(model, W_U_norm)
    svd_results = analyze_svd(model)
    align_results = analyze_embedding_vs_unembedding(model)

    # Combine results
    all_results = {
        "geometry": geom_results,
        "uniqueness": uniq_results,
        "svd": svd_results,
        "alignment": align_results,
    }

    with open(RESULTS_DIR / "data" / "exp1_geometry.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 1 complete. Results saved to results/data/exp1_geometry.json")
    print("Plots saved to results/plots/")
    print("=" * 60)

    return model, uniqueness


if __name__ == "__main__":
    main()
