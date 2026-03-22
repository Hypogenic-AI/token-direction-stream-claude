"""Experiment 3: Copying Fidelity vs Token Direction Distinctiveness.

Tests whether tokens with more unique directions in the residual stream
are copied more accurately by the model.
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


def generate_induction_prompts(tokenizer, n_prompts=500):
    """Generate simple induction prompts: 'A B ... A → B'

    We test across many different tokens to see if copy accuracy
    varies with token direction distinctiveness.
    """
    # Find single-token words (space-prefixed)
    single_tokens = []
    for i in range(tokenizer.vocab_size):
        tok = tokenizer.decode([i])
        # Only use space-prefixed alphabetic tokens (clean single tokens)
        if tok.startswith(" ") and tok.strip().isalpha() and len(tok.strip()) >= 3:
            single_tokens.append(i)

    print(f"Found {len(single_tokens)} single-token words")

    # Sample tokens for testing
    selected = random.sample(single_tokens, min(n_prompts, len(single_tokens)))

    prompts = []
    for token_id in selected:
        token_str = tokenizer.decode([token_id])
        # Template: "X is Y. X is" → model should predict Y (or at least attend to X's previous occurrence)
        # Actually for pure copying/induction: "The X was good. The X was" → predict "good"
        # But we want to test if the model copies the SPECIFIC token X
        # Better: use direct repetition pattern that triggers induction
        # "word1 word2 word3 word1" → model should predict word2

        # Simpler: " A B C D A" → induction heads should predict B
        # We'll use: " TOKEN rest TOKEN" → predict rest
        filler = " thing"
        prompt = f"{token_str}{filler}{token_str}"
        prompts.append({
            "prompt": prompt,
            "target_token_id": tokenizer.encode(filler)[0],
            "repeated_token_id": token_id,
            "repeated_token_str": token_str.strip(),
        })

    return prompts


def generate_diverse_copy_prompts(tokenizer, n_prompts=500):
    """Generate prompts that specifically test copying of the target token itself.

    Pattern: "When X and Y went to the store, Y gave a present to" → X
    This tests IOI-style copying where the model must output a specific token.
    """
    # Find name tokens (single-token names with space prefix)
    names = []
    name_candidates = [" Alice", " Bob", " Charlie", " David", " Emma", " Frank",
                       " Grace", " Henry", " Iris", " Jack", " Kate", " Leo",
                       " Mary", " Nick", " Oscar", " Paul", " Quinn", " Rose",
                       " Sarah", " Tom", " Uma", " Victor", " Wendy", " Zach",
                       " James", " Julia", " Kevin", " Lisa", " Mark", " Nancy",
                       " Peter", " Rachel", " Steve", " Tina", " Will", " Diana",
                       " George", " Helen", " Ivan", " Jane"]

    for name in name_candidates:
        encoded = tokenizer.encode(name)
        if len(encoded) == 1:
            names.append((encoded[0], name.strip()))

    print(f"Found {len(names)} single-token names")

    templates = [
        "When {io} and {s} went to the store, {s} gave a drink to",
        "When {io} and {s} walked to the park, {s} said hello to",
        "When {io} and {s} entered the room, {s} handed a book to",
        "After {io} and {s} met at the cafe, {s} gave a gift to",
    ]

    prompts = []
    for i in range(min(n_prompts, len(names) * (len(names) - 1) * len(templates))):
        io_idx = i % len(names)
        s_idx = (i // len(names) + 1 + io_idx) % len(names)
        if s_idx == io_idx:
            s_idx = (s_idx + 1) % len(names)
        t_idx = i % len(templates)

        io_id, io_name = names[io_idx]
        s_id, s_name = names[s_idx]

        prompt = templates[t_idx].format(io=io_name, s=s_name)
        prompts.append({
            "prompt": prompt,
            "target_token_id": io_id,
            "target_token_str": io_name,
        })

    return prompts[:n_prompts]


def measure_copy_accuracy(model, prompts, batch_size=32):
    """Run prompts through the model and measure copying accuracy."""
    tokenizer = model.tokenizer
    results = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="Measuring copy accuracy"):
        batch = prompts[i:i + batch_size]
        texts = [p["prompt"] for p in batch]

        # Tokenize with padding
        tokens = tokenizer(texts, return_tensors="pt", padding=True)
        input_ids = tokens["input_ids"].to(model.cfg.device)

        with torch.no_grad():
            logits = model(input_ids)  # [batch, seq, vocab]

        for j, prompt_data in enumerate(batch):
            # Get logits at last position
            seq_len = (input_ids[j] != tokenizer.pad_token_id).sum() if tokenizer.pad_token_id is not None else input_ids.shape[1]
            last_logits = logits[j, seq_len - 1]  # [vocab]

            target_id = prompt_data["target_token_id"]
            target_logit = last_logits[target_id].item()
            target_rank = (last_logits > target_logit).sum().item()
            top_pred = last_logits.argmax().item()

            results.append({
                **prompt_data,
                "target_logit": target_logit,
                "target_rank": target_rank,
                "correct_top1": top_pred == target_id,
                "correct_top5": target_rank < 5,
                "correct_top10": target_rank < 10,
                "top_pred_token": tokenizer.decode([top_pred]),
            })

    return results


def compute_token_uniqueness(model):
    """Compute per-token uniqueness score from W_U."""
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
    uniqueness = 1.0 - max_sims
    return uniqueness


def correlate_fidelity_and_uniqueness(copy_results, uniqueness, prompt_type="ioi"):
    """Test correlation between token direction uniqueness and copy accuracy."""
    token_ids = []
    copy_correct = []
    copy_ranks = []
    uniq_scores = []

    for r in copy_results:
        tid = r["target_token_id"]
        token_ids.append(tid)
        copy_correct.append(1 if r["correct_top1"] else 0)
        copy_ranks.append(r["target_rank"])
        uniq_scores.append(uniqueness[tid])

    token_ids = np.array(token_ids)
    copy_correct = np.array(copy_correct)
    copy_ranks = np.array(copy_ranks)
    uniq_scores = np.array(uniq_scores)

    # Spearman correlation: uniqueness vs rank (lower rank = better copy)
    spearman_r, spearman_p = stats.spearmanr(uniq_scores, copy_ranks)

    # Point-biserial correlation: uniqueness vs correct (binary)
    pb_r, pb_p = stats.pointbiserialr(copy_correct, uniq_scores)

    # Aggregate by unique token
    token_to_results = {}
    for tid, correct, rank, uniq in zip(token_ids, copy_correct, copy_ranks, uniq_scores):
        if tid not in token_to_results:
            token_to_results[tid] = {"correct": [], "ranks": [], "uniqueness": uniq}
        token_to_results[tid]["correct"].append(correct)
        token_to_results[tid]["ranks"].append(rank)

    agg_uniq = []
    agg_acc = []
    agg_rank = []
    for tid, data in token_to_results.items():
        agg_uniq.append(data["uniqueness"])
        agg_acc.append(np.mean(data["correct"]))
        agg_rank.append(np.mean(data["ranks"]))

    agg_spearman_r, agg_spearman_p = stats.spearmanr(agg_uniq, agg_rank)

    results = {
        "n_prompts": len(copy_results),
        "overall_top1_accuracy": float(np.mean(copy_correct)),
        "overall_top5_accuracy": float(np.mean(np.array([r["correct_top5"] for r in copy_results]))),
        "mean_target_rank": float(np.mean(copy_ranks)),
        "spearman_uniqueness_vs_rank": {"r": float(spearman_r), "p": float(spearman_p)},
        "pointbiserial_uniqueness_vs_correct": {"r": float(pb_r), "p": float(pb_p)},
        "aggregated_spearman": {"r": float(agg_spearman_r), "p": float(agg_spearman_p)},
        "n_unique_tokens": len(token_to_results),
    }

    print(f"\n{prompt_type} results:")
    print(f"  Top-1 accuracy: {results['overall_top1_accuracy']:.3f}")
    print(f"  Mean target rank: {results['mean_target_rank']:.1f}")
    print(f"  Spearman(uniqueness, rank): r={spearman_r:.3f}, p={spearman_p:.3e}")
    print(f"  Aggregated Spearman: r={agg_spearman_r:.3f}, p={agg_spearman_p:.3e}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(agg_uniq, agg_rank, alpha=0.5, s=20, color="steelblue")
    axes[0].set_xlabel("Token Uniqueness Score")
    axes[0].set_ylabel("Mean Target Rank (lower=better copy)")
    axes[0].set_title(f"{prompt_type}: Uniqueness vs Copy Rank\n"
                      f"Spearman r={agg_spearman_r:.3f}, p={agg_spearman_p:.3e}")

    axes[1].scatter(agg_uniq, agg_acc, alpha=0.5, s=20, color="coral")
    axes[1].set_xlabel("Token Uniqueness Score")
    axes[1].set_ylabel("Mean Copy Accuracy (Top-1)")
    axes[1].set_title(f"{prompt_type}: Uniqueness vs Accuracy")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"exp3_fidelity_vs_uniqueness_{prompt_type}.png", dpi=150)
    plt.close()

    return results


def main():
    print("=" * 60)
    print("EXPERIMENT 3: Copying Fidelity vs Direction Distinctiveness")
    print("=" * 60)

    model = transformer_lens.HookedTransformer.from_pretrained("gpt2", device="cuda:0")
    tokenizer = model.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Compute uniqueness
    uniqueness = compute_token_uniqueness(model)

    # Test 1: IOI-style copying
    print("\n--- IOI-style copying ---")
    ioi_prompts = generate_diverse_copy_prompts(tokenizer, n_prompts=200)
    ioi_results = measure_copy_accuracy(model, ioi_prompts)
    ioi_correlation = correlate_fidelity_and_uniqueness(ioi_results, uniqueness, "IOI")

    # Test 2: Induction-style copying
    print("\n--- Induction-style copying ---")
    induction_prompts = generate_induction_prompts(tokenizer, n_prompts=500)
    induction_results = measure_copy_accuracy(model, induction_prompts)
    induction_correlation = correlate_fidelity_and_uniqueness(
        induction_results, uniqueness, "Induction")

    # Save all results
    all_results = {
        "ioi": ioi_correlation,
        "induction": induction_correlation,
    }
    with open(RESULTS_DIR / "data" / "exp3_copy_fidelity.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("Experiment 3 complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
