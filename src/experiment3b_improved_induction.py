"""Experiment 3b: Improved induction test with diverse target tokens.

The original Exp 3 induction prompts used a constant target ("red"),
which made correlation analysis impossible. This version uses diverse
token pairs to properly test whether uniqueness affects copy fidelity.
"""

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


def compute_token_uniqueness(model):
    W_U = model.W_U.detach()
    W_U_norm = W_U / W_U.norm(dim=0, keepdim=True)
    d_model, d_vocab = W_U_norm.shape
    max_sims = []
    batch_size = 2000
    for i in tqdm(range(0, d_vocab, batch_size), desc="Computing uniqueness"):
        end_i = min(i + batch_size, d_vocab)
        batch = W_U_norm[:, i:end_i]
        sims = (batch.T @ W_U_norm).cpu().numpy()
        for k in range(end_i - i):
            sims[k, i + k] = -2.0
        max_sims.append(np.max(sims, axis=1))
    max_sims = np.concatenate(max_sims)
    return 1.0 - max_sims


def main():
    print("=" * 60)
    print("EXPERIMENT 3b: Improved Induction Copy Test")
    print("=" * 60)

    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cuda:0")
    tokenizer = model.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    uniqueness = compute_token_uniqueness(model)

    # Find clean single-token words
    single_tokens = []
    for i in range(tokenizer.vocab_size):
        tok = tokenizer.decode([i])
        if tok.startswith(" ") and tok.strip().isalpha() and 3 <= len(tok.strip()) <= 8:
            single_tokens.append(i)
    print(f"Found {len(single_tokens)} single-token words")

    # Generate induction prompts with DIVERSE targets
    # Pattern: "A B C D A" → model should predict B (induction)
    # We vary B (the target) across many different tokens
    random.shuffle(single_tokens)
    n_test = min(1000, len(single_tokens) // 2)

    prompts = []
    for i in range(n_test):
        trigger_id = single_tokens[2 * i]
        target_id = single_tokens[2 * i + 1]
        trigger = tokenizer.decode([trigger_id])
        target = tokenizer.decode([target_id])
        # Build induction pattern: "trigger target filler trigger" → should predict target
        prompt = f"{trigger}{target} is good.{trigger}"
        prompts.append({
            "prompt": prompt,
            "target_token_id": target_id,
            "trigger_token_id": trigger_id,
            "target_str": target.strip(),
            "trigger_str": trigger.strip(),
        })

    print(f"Generated {len(prompts)} induction prompts with diverse targets")

    # Run model
    token_ids = []
    copy_ranks = []
    copy_correct = []
    uniq_scores = []
    target_logits_list = []

    batch_size = 64
    for i in tqdm(range(0, len(prompts), batch_size), desc="Running model"):
        batch = prompts[i:i + batch_size]
        texts = [p["prompt"] for p in batch]

        tokens = tokenizer(texts, return_tensors="pt", padding=True)
        input_ids = tokens["input_ids"].to(model.cfg.device)

        with torch.no_grad():
            logits = model(input_ids)

        for j, p in enumerate(batch):
            seq_len = (input_ids[j] != tokenizer.pad_token_id).sum()
            last_logits = logits[j, seq_len - 1]
            target_id = p["target_token_id"]
            target_logit = last_logits[target_id].item()
            rank = (last_logits > target_logit).sum().item()

            token_ids.append(target_id)
            copy_ranks.append(rank)
            copy_correct.append(1 if rank == 0 else 0)
            uniq_scores.append(uniqueness[target_id])
            target_logits_list.append(target_logit)

    token_ids = np.array(token_ids)
    copy_ranks = np.array(copy_ranks)
    copy_correct = np.array(copy_correct)
    uniq_scores = np.array(uniq_scores)
    target_logits_arr = np.array(target_logits_list)

    # Statistics
    top1_acc = np.mean(copy_correct)
    top5_acc = np.mean(copy_ranks < 5)
    top10_acc = np.mean(copy_ranks < 10)
    mean_rank = np.mean(copy_ranks)
    median_rank = np.median(copy_ranks)

    print(f"\nResults:")
    print(f"  Top-1 accuracy: {top1_acc:.3f}")
    print(f"  Top-5 accuracy: {top5_acc:.3f}")
    print(f"  Top-10 accuracy: {top10_acc:.3f}")
    print(f"  Mean rank: {mean_rank:.1f}, Median rank: {median_rank:.1f}")

    # Correlation: uniqueness vs rank
    sp_r, sp_p = stats.spearmanr(uniq_scores, copy_ranks)
    print(f"  Spearman(uniqueness, rank): r={sp_r:.4f}, p={sp_p:.3e}")

    # Correlation: uniqueness vs logit
    sp_r2, sp_p2 = stats.spearmanr(uniq_scores, target_logits_arr)
    print(f"  Spearman(uniqueness, logit): r={sp_r2:.4f}, p={sp_p2:.3e}")

    # Also test token frequency as a confound
    # Higher-frequency tokens might be both more unique and better copied
    # Use token_id as rough proxy for frequency (lower IDs tend to be more frequent in BPE)
    sp_r3, sp_p3 = stats.spearmanr(token_ids, copy_ranks)
    print(f"  Spearman(token_id, rank): r={sp_r3:.4f}, p={sp_p3:.3e}")

    # Bin uniqueness into quantiles and compare
    n_bins = 5
    bin_edges = np.percentile(uniq_scores, np.linspace(0, 100, n_bins + 1))
    bin_results = []
    for b in range(n_bins):
        mask = (uniq_scores >= bin_edges[b]) & (uniq_scores < bin_edges[b + 1] + 1e-9)
        if mask.sum() > 0:
            bin_results.append({
                "bin": b,
                "uniqueness_range": f"[{bin_edges[b]:.3f}, {bin_edges[b+1]:.3f})",
                "n": int(mask.sum()),
                "mean_rank": float(np.mean(copy_ranks[mask])),
                "top1_acc": float(np.mean(copy_correct[mask])),
                "mean_logit": float(np.mean(target_logits_arr[mask])),
            })
            print(f"  Bin {b} (uniq {bin_edges[b]:.3f}-{bin_edges[b+1]:.3f}): "
                  f"n={mask.sum()}, top1={np.mean(copy_correct[mask]):.3f}, "
                  f"mean_rank={np.mean(copy_ranks[mask]):.1f}")

    results = {
        "n_prompts": len(prompts),
        "top1_accuracy": float(top1_acc),
        "top5_accuracy": float(top5_acc),
        "top10_accuracy": float(top10_acc),
        "mean_rank": float(mean_rank),
        "median_rank": float(median_rank),
        "spearman_uniqueness_rank": {"r": float(sp_r), "p": float(sp_p)},
        "spearman_uniqueness_logit": {"r": float(sp_r2), "p": float(sp_p2)},
        "spearman_tokenid_rank": {"r": float(sp_r3), "p": float(sp_p3)},
        "binned_results": bin_results,
    }

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Scatter: uniqueness vs rank (log scale)
    axes[0].scatter(uniq_scores, np.clip(copy_ranks, 1, None), alpha=0.3, s=10, color="steelblue")
    axes[0].set_xlabel("Token Uniqueness")
    axes[0].set_ylabel("Copy Rank (log, lower=better)")
    axes[0].set_yscale("log")
    axes[0].set_title(f"Uniqueness vs Copy Rank\nSpearman r={sp_r:.4f}, p={sp_p:.3e}")

    # Scatter: uniqueness vs logit
    axes[1].scatter(uniq_scores, target_logits_arr, alpha=0.3, s=10, color="coral")
    axes[1].set_xlabel("Token Uniqueness")
    axes[1].set_ylabel("Target Token Logit")
    axes[1].set_title(f"Uniqueness vs Target Logit\nSpearman r={sp_r2:.4f}, p={sp_p2:.3e}")

    # Binned bar plot
    bin_labels = [b["uniqueness_range"] for b in bin_results]
    bin_accs = [b["top1_acc"] for b in bin_results]
    axes[2].bar(range(len(bin_labels)), bin_accs, color="steelblue", alpha=0.8)
    axes[2].set_xticks(range(len(bin_labels)))
    axes[2].set_xticklabels(bin_labels, rotation=30, ha="right", fontsize=8)
    axes[2].set_xlabel("Uniqueness Bin")
    axes[2].set_ylabel("Top-1 Copy Accuracy")
    axes[2].set_title("Copy Accuracy by Uniqueness Quintile")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3b_improved_induction.png", dpi=150)
    plt.close()

    with open(RESULTS_DIR / "data" / "exp3b_improved_induction.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nExperiment 3b complete.")


if __name__ == "__main__":
    main()
