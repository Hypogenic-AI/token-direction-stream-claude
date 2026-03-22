"""Experiment 4: Layer-wise Token Direction Tracking.

Tracks how token identity is represented across layers during copying,
using the logit lens and Direct Logit Attribution (DLA).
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


def logit_lens_analysis(model, prompts, target_key="target_token_id"):
    """Apply logit lens at each layer to track when the target token direction appears."""
    tokenizer = model.tokenizer
    n_layers = model.cfg.n_layers

    all_target_ranks = []  # [n_prompts, n_layers+1]  (after each layer + after embed)
    all_target_logits = []

    for prompt_data in tqdm(prompts, desc="Logit lens"):
        text = prompt_data["prompt"]
        target_id = prompt_data[target_key]

        tokens = model.to_tokens(text)
        _, cache = model.run_with_cache(tokens)

        ranks_per_layer = []
        logits_per_layer = []

        for layer in range(n_layers + 1):
            if layer == 0:
                # After embedding (before any transformer blocks)
                resid = cache["hook_embed"] + cache["hook_pos_embed"]
                resid = resid[0, -1]  # Last position
            else:
                resid = cache[f"blocks.{layer-1}.hook_resid_post"][0, -1]

            # Apply layer norm (important for logit lens accuracy)
            normed = model.ln_final(resid)
            logits = normed @ model.W_U + model.b_U  # [d_vocab]

            target_logit = logits[target_id].item()
            target_rank = (logits > target_logit).sum().item()

            ranks_per_layer.append(target_rank)
            logits_per_layer.append(target_logit)

        all_target_ranks.append(ranks_per_layer)
        all_target_logits.append(logits_per_layer)

    return np.array(all_target_ranks), np.array(all_target_logits)


def direct_logit_attribution(model, prompts, target_key="target_token_id"):
    """Compute Direct Logit Attribution for each head at each layer.

    DLA measures how much each attention head's output contributes
    to the logit of the target token at the final position.
    """
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads

    # Accumulate DLA across prompts
    dla_sum = np.zeros((n_layers, n_heads))
    n_prompts = 0

    for prompt_data in tqdm(prompts, desc="DLA"):
        text = prompt_data["prompt"]
        target_id = prompt_data[target_key]

        tokens = model.to_tokens(text)
        _, cache = model.run_with_cache(tokens)

        # Get the unembedding direction for target token
        target_dir = model.W_U[:, target_id]  # [d_model]
        # Apply final layer norm scaling (approximate)
        # DLA = head_output · W_U[:, target]

        for layer in range(n_layers):
            # Get per-head output at last position
            # hook_result stores the output of each head before summing
            head_outputs = cache[f"blocks.{layer}.attn.hook_z"][0, -1]  # [n_heads, d_head]
            # Project through W_O to get d_model-dimensional output per head
            W_O_layer = model.W_O[layer]  # [n_heads, d_head, d_model]

            for head in range(n_heads):
                # Project z through W_O to get head output in d_model space
                head_out = head_outputs[head] @ W_O_layer[head]  # [d_model]
                dla = (head_out @ target_dir).item()
                dla_sum[layer, head] += dla

        n_prompts += 1

    dla_mean = dla_sum / n_prompts
    return dla_mean


def plot_logit_lens(ranks, logits, title="Logit Lens"):
    """Plot logit lens results showing target token rank across layers."""
    n_layers = ranks.shape[1]
    layers = np.arange(n_layers)
    layer_labels = ["Embed"] + [f"L{i}" for i in range(n_layers - 1)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Rank plot
    mean_ranks = np.mean(ranks, axis=0)
    std_ranks = np.std(ranks, axis=0)
    median_ranks = np.median(ranks, axis=0)

    axes[0].plot(layers, mean_ranks, "o-", color="steelblue", label="Mean rank")
    axes[0].fill_between(layers, mean_ranks - std_ranks, mean_ranks + std_ranks,
                         alpha=0.2, color="steelblue")
    axes[0].plot(layers, median_ranks, "s--", color="coral", label="Median rank", alpha=0.8)
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Target Token Rank (lower = better)")
    axes[0].set_title(f"{title}: Target Token Rank")
    axes[0].set_xticks(layers)
    axes[0].set_xticklabels(layer_labels, rotation=45, fontsize=8)
    axes[0].legend()
    axes[0].set_yscale("log")

    # Logit plot
    mean_logits = np.mean(logits, axis=0)
    std_logits = np.std(logits, axis=0)

    axes[1].plot(layers, mean_logits, "o-", color="steelblue", label="Mean logit")
    axes[1].fill_between(layers, mean_logits - std_logits, mean_logits + std_logits,
                         alpha=0.2, color="steelblue")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Target Token Logit")
    axes[1].set_title(f"{title}: Target Token Logit")
    axes[1].set_xticks(layers)
    axes[1].set_xticklabels(layer_labels, rotation=45, fontsize=8)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"exp4_logit_lens_{title.replace(' ', '_').lower()}.png", dpi=150)
    plt.close()


def plot_dla(dla_mean, title="DLA"):
    """Plot DLA heatmap showing which heads contribute to copying."""
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(dla_mean.T, cmap="RdBu_r", aspect="auto",
                   vmin=-np.abs(dla_mean).max(), vmax=np.abs(dla_mean).max())
    ax.set_xlabel("Layer")
    ax.set_ylabel("Head")
    ax.set_title(f"Direct Logit Attribution: {title}\n(Red=promotes target, Blue=suppresses)")
    ax.set_xticks(range(dla_mean.shape[0]))
    ax.set_yticks(range(dla_mean.shape[1]))
    plt.colorbar(im, ax=ax, label="Mean DLA")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"exp4_dla_{title.replace(' ', '_').lower()}.png", dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("EXPERIMENT 4: Layer-wise Token Direction Tracking")
    print("=" * 60)

    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cuda:0")
    tokenizer = model.tokenizer

    # Load evaluation prompts
    with open("datasets/evaluation_prompts.json") as f:
        eval_data = json.load(f)

    # IOI prompts
    ioi_prompts = []
    for p in eval_data["ioi_prompts"]:
        encoded = tokenizer.encode(" " + p["expected"])
        if len(encoded) == 1:
            ioi_prompts.append({
                "prompt": p["prompt"],
                "target_token_id": encoded[0],
                "target_name": p["expected"],
            })
    print(f"\nIOI prompts: {len(ioi_prompts)}")

    # Induction prompts
    induction_prompts = []
    for p in eval_data["induction_prompts"]:
        # For "The apple is red. The apple is", target is "red"
        encoded = tokenizer.encode(" red")
        if len(encoded) == 1:
            induction_prompts.append({
                "prompt": p["prompt"],
                "target_token_id": encoded[0],
                "target_name": "red",
            })
    print(f"Induction prompts: {len(induction_prompts)}")

    # Also add diverse IOI prompts
    names = [" Alice", " Bob", " Charlie", " David", " Emma", " Frank",
             " Grace", " Henry", " Jack", " Kate", " Leo", " Mary"]
    templates = [
        "When {io} and {s} went to the store, {s} gave a drink to",
        "After {io} and {s} met at the cafe, {s} gave a gift to",
    ]
    for io_name in names:
        for s_name in names:
            if io_name == s_name:
                continue
            encoded = tokenizer.encode(io_name)
            if len(encoded) != 1:
                continue
            for tmpl in templates:
                ioi_prompts.append({
                    "prompt": tmpl.format(io=io_name.strip(), s=s_name.strip()),
                    "target_token_id": encoded[0],
                    "target_name": io_name.strip(),
                })
    # Limit to avoid excessive compute
    if len(ioi_prompts) > 50:
        ioi_prompts = random.sample(ioi_prompts, 50)
    print(f"Total IOI prompts for logit lens: {len(ioi_prompts)}")

    # Logit Lens analysis
    print("\n--- Logit Lens: IOI ---")
    ioi_ranks, ioi_logits = logit_lens_analysis(model, ioi_prompts)
    plot_logit_lens(ioi_ranks, ioi_logits, "IOI Copying")

    print("\n--- Logit Lens: Induction ---")
    ind_ranks, ind_logits = logit_lens_analysis(model, induction_prompts)
    plot_logit_lens(ind_ranks, ind_logits, "Induction Copying")

    # DLA analysis (use smaller subset for speed)
    print("\n--- DLA: IOI ---")
    ioi_dla = direct_logit_attribution(model, ioi_prompts[:30])
    plot_dla(ioi_dla, "IOI")

    print("\n--- DLA: Induction ---")
    ind_dla = direct_logit_attribution(model, induction_prompts)
    plot_dla(ind_dla, "Induction")

    # Identify top contributing heads
    def top_heads(dla, n=10):
        flat = dla.flatten()
        top_idx = np.argsort(flat)[-n:][::-1]
        bottom_idx = np.argsort(flat)[:n]
        results = {"top_positive": [], "top_negative": []}
        for idx in top_idx:
            l, h = divmod(idx, dla.shape[1])
            results["top_positive"].append({
                "head": f"L{l}H{h}", "dla": float(dla[l, h])
            })
        for idx in bottom_idx:
            l, h = divmod(idx, dla.shape[1])
            results["top_negative"].append({
                "head": f"L{l}H{h}", "dla": float(dla[l, h])
            })
        return results

    ioi_top = top_heads(ioi_dla)
    ind_top = top_heads(ind_dla)

    print("\nTop IOI copying heads (by DLA):")
    for h in ioi_top["top_positive"][:5]:
        print(f"  {h['head']}: DLA={h['dla']:.3f}")
    print("Top IOI suppressing heads:")
    for h in ioi_top["top_negative"][:5]:
        print(f"  {h['head']}: DLA={h['dla']:.3f}")

    print("\nTop Induction copying heads (by DLA):")
    for h in ind_top["top_positive"][:5]:
        print(f"  {h['head']}: DLA={h['dla']:.3f}")

    # Save results
    all_results = {
        "ioi_logit_lens": {
            "mean_ranks_per_layer": np.mean(ioi_ranks, axis=0).tolist(),
            "median_ranks_per_layer": np.median(ioi_ranks, axis=0).tolist(),
            "mean_logits_per_layer": np.mean(ioi_logits, axis=0).tolist(),
        },
        "induction_logit_lens": {
            "mean_ranks_per_layer": np.mean(ind_ranks, axis=0).tolist(),
            "median_ranks_per_layer": np.median(ind_ranks, axis=0).tolist(),
            "mean_logits_per_layer": np.mean(ind_logits, axis=0).tolist(),
        },
        "ioi_dla_top_heads": ioi_top,
        "induction_dla_top_heads": ind_top,
        "ioi_dla_matrix": ioi_dla.tolist(),
        "induction_dla_matrix": ind_dla.tolist(),
    }

    with open(RESULTS_DIR / "data" / "exp4_layer_tracking.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 4 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
