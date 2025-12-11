"""
analytics/analytics.py

Offline analytics for a trained CodeToDoc decoder-only Transformer.

Assumes directory layout:

    project_root/
        train.py
        tokenizer.json
        analytics/
            best_model.pt
            analytics.py

This script will create the following directories under analytics/:

    model_stats/
    likelihood_metrics/
    text_metrics/
    entropy_stats/
    performance/

Each directory will contain CSV / JSON / PNG files for the corresponding
statistics.
"""

import os
import sys
import csv
import json
import math
import time
import random
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt

try:
    from torchmetrics.text import BLEUScore
    HAS_TORCHMETRICS = True
except ImportError:
    HAS_TORCHMETRICS = False

# We import evaluate lazily inside the text-metrics function
# to keep this script usable even if evaluate is not installed.
# TODO hugging face metrics require dependencies absl rouge_score 
#   nltk which I couldn't set up with conda


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from train import (  # type: ignore
    CodeToDocModel,
    CodeToDocDataset,
    filter_dataset,
    generate_greedy,
)

CHECKPOINT_PATH = os.path.join(CURRENT_DIR, "best_model.pt")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "tokenizer.json")

# Model / data hyperparams (must match training)
MAX_SEQ_LEN = 512
EVAL_BATCH_SIZE = 32

# How many samples / batches to use for various analytics
# You can increase these if inference is cheap on your hardware
NLL_MAX_BATCHES_PER_SPLIT: Dict[str, Optional[int]] = {
    # None => use full split, 0 => skip
    "train": 100,          # limited train for overfitting check
    "validation": 400,     # ~400 * 32 ≈ 12.8k examples
    "test": 400,
}

PER_EXAMPLE_MAX_SAMPLES = 10000  # per split for per-example NLL CSV
GEN_METRICS_NUM_SAMPLES = 400    # number of test samples for BLEU/ROUGE/...
MAX_NEW_TOKENS_GENERATION = 100

# Entropy computation: cap total doc tokens to keep cost reasonable
ENTROPY_MAX_DOC_TOKENS = 50000

# Throughput / latency benchmarking
PERF_BATCH_SIZE = 32
THROUGHPUT_WARMUP_BATCHES = 5
THROUGHPUT_MEASURE_BATCHES = 80

# Length bins for docstring-length-conditional metrics
LENGTH_BINS: Dict[str, Tuple[int, int]] = {
    "1-32": (1, 32),
    "33-64": (33, 64),
    "65-128": (65, 128),
    "129-256": (129, 256),
    "257-512": (257, 512),
}

# Whether to run heavy semantic metrics that require large external models
# (BERTScore, BLEURT). Set to False if analytics is too slow
USE_HEAVY_SEMANTIC_METRICS = True


# Util

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_output_dirs() -> Dict[str, str]:
    dirs = {
        "model_stats": os.path.join(CURRENT_DIR, "model_stats"),
        "likelihood_metrics": os.path.join(CURRENT_DIR, "likelihood_metrics"),
        "text_metrics": os.path.join(CURRENT_DIR, "text_metrics"),
        "entropy_stats": os.path.join(CURRENT_DIR, "entropy_stats"),
        "performance": os.path.join(CURRENT_DIR, "performance"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


# Load model & tokenizer & dataset

def load_tokenizer(path: str) -> Tokenizer:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tokenizer file not found at {path}")
    tokenizer = Tokenizer.from_file(path)
    return tokenizer


def load_model(checkpoint_path: str, device: torch.device) -> CodeToDocModel:
    """Instantiate CodeToDocModel with defaults and load checkpoint."""
    model = CodeToDocModel()  # defaults match training hyperparams
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Support both { 'model_state_dict': ... } and plain state_dict checkpoints
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_and_filter_splits(tokenizer: Tokenizer):
    """
    Load CodeSearchNet Python subset and filter it in the same way as train.py.
    Returns:
        dict: {"train": Dataset, "validation": Dataset, "test": Dataset}
    """
    print("Loading CodeSearchNet dataset (Python subset).")

    dataset = load_dataset("claudios/code_search_net", "python")
    train_data = dataset["train"]
    val_data = dataset["validation"]
    test_data = dataset["test"]

    print(f"Raw train size: {len(train_data)}")
    print(f"Raw validation size: {len(val_data)}")
    print(f"Raw test size: {len(test_data)}")

    print("\nFiltering splits (same criteria as train.py)...")
    train_filtered = filter_dataset(train_data, tokenizer)
    val_filtered = filter_dataset(val_data, tokenizer)
    test_filtered = filter_dataset(test_data, tokenizer)

    return {
        "train": train_filtered,
        "validation": val_filtered,
        "test": test_filtered,
    }


def make_dataloader(split_dataset, tokenizer: Tokenizer, batch_size: int, device: torch.device):
    ds = CodeToDocDataset(split_dataset, tokenizer, max_seq_len=MAX_SEQ_LEN)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )
    return ds, dl


# 1. Model-level statistics + plots

def plot_params_per_layer(model: CodeToDocModel, out_dir: str):
    layer_param_counts: List[int] = []
    layer_names: List[str] = []

    groups: List[Tuple[str, List[torch.nn.Parameter]]] = []

    if hasattr(model, "token_embedding"):
        groups.append(("embeddings", [p for n, p in model.named_parameters() if n.startswith("token_embedding")]))

    # Positional encoding (likely sinusoidal; may have no trainable params)
    pos_params = [p for n, p in model.named_parameters() if n.startswith("pos_encoding")]
    if pos_params:
        groups.append(("positional", pos_params))

    # Per decoder block
    for i, block in enumerate(model.decoder_blocks):
        block_params = list(block.parameters())
        groups.append((f"block_{i}", block_params))

    if hasattr(model, "lm_head"):
        groups.append(("lm_head", [p for n, p in model.named_parameters() if n.startswith("lm_head")]))

    for name, params in groups:
        count = sum(p.numel() for p in params)
        layer_names.append(name)
        layer_param_counts.append(count)

    if not layer_names:
        return

    plt.figure(figsize=(10, 4))
    plt.bar(range(len(layer_param_counts)), layer_param_counts)
    plt.xticks(range(len(layer_param_counts)), layer_names, rotation=45, ha="right")
    plt.ylabel("Number of parameters")
    plt.title("Parameters per module / layer")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "params_per_layer.png"))
    plt.close()


def compute_model_level_stats(model: CodeToDocModel, out_dir: str):
    print("Section 1: Model-level statistics")

    # Architecture summary
    d_model = model.token_embedding.embedding_dim
    vocab_size = model.token_embedding.num_embeddings
    n_layers = len(model.decoder_blocks)
    n_heads = model.decoder_blocks[0].attention.n_heads
    d_ff = model.decoder_blocks[0].feed_forward.w.out_features
    max_seq_len = getattr(model, "max_seq_len", None)

    arch_summary = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "head_dim": d_model // n_heads,
        "d_ff_over_d_model": d_ff / d_model,
        "max_seq_len": max_seq_len,
    }

    with open(os.path.join(out_dir, "architecture_summary.json"), "w", encoding="utf-8") as f:
        json.dump(arch_summary, f, indent=2)

    # Parameter statistics per module
    param_stats_path = os.path.join(out_dir, "parameter_stats.csv")
    fieldnames = [
        "name",
        "shape",
        "num_params",
        "trainable",
        "mean",
        "std",
        "min",
        "max",
        "l2_norm",
    ]

    total_params = 0
    total_trainable_params = 0
    all_weights: List[torch.Tensor] = []

    with open(param_stats_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for name, param in model.named_parameters():
            data = param.detach().cpu().float()
            num_params = data.numel()
            total_params += num_params
            if param.requires_grad:
                total_trainable_params += num_params

            flat = data.view(-1)
            all_weights.append(flat)

            row = {
                "name": name,
                "shape": list(param.shape),
                "num_params": int(num_params),
                "trainable": bool(param.requires_grad),
                "mean": float(flat.mean().item()),
                "std": float(flat.std(unbiased=False).item()),
                "min": float(flat.min().item()),
                "max": float(flat.max().item()),
                "l2_norm": float(torch.linalg.norm(flat).item()),
            }
            writer.writerow(row)

    # Global parameter summary
    global_summary = {
        "total_params": int(total_params),
        "total_trainable_params": int(total_trainable_params),
    }
    with open(os.path.join(out_dir, "global_param_summary.json"), "w", encoding="utf-8") as f:
        json.dump(global_summary, f, indent=2)

    # Histogram of all weights
    print("  Building global weight histogram...")
    all_weights_tensor = torch.cat(all_weights)
    plt.figure()
    plt.hist(all_weights_tensor.numpy(), bins=100)
    plt.title("Global weight distribution")
    plt.xlabel("Weight value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "weight_histogram.png"))
    plt.close()

    # Parameters per layer plot
    plot_params_per_layer(model, out_dir)


# 2. Likelihood-based metrics (NLL, PPL, length-binned, per-example) + plots

def plot_nll_histogram(per_example_csv: str, out_path: str, title: str):
    nlls: List[float] = []
    with open(per_example_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                nlls.append(float(row["nll_per_token"]))
            except Exception:
                continue

    if not nlls:
        return

    plt.figure()
    plt.hist(nlls, bins=50)
    plt.xlabel("NLL per doc token", fontsize=14)
    plt.ylabel("Count", fontsize=14)
    plt.title(title, fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_nll_vs_length(per_example_csv: str, out_path: str, title: str):
    lengths: List[int] = []
    nlls: List[float] = []
    with open(per_example_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                L = int(row["doc_tokens"])
                n = float(row["nll_per_token"])
            except Exception:
                continue
            lengths.append(L)
            nlls.append(n)

    if not lengths:
        return

    plt.figure()
    plt.hexbin(lengths, nlls, gridsize=40)
    plt.xlabel("Doc tokens")
    plt.ylabel("NLL per token")
    plt.title(title)
    plt.colorbar(label="Count")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_length_bin_ppl(length_bin_csv: str, out_path: str, title: str):
    bins: List[str] = []
    ppls: List[float] = []
    with open(length_bin_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            val = row.get("perplexity")
            if val in ("", None):
                continue
            try:
                ppls.append(float(val))
                bins.append(row["length_bin"])
            except Exception:
                continue

    if not bins:
        return

    plt.figure()
    plt.bar(range(len(bins)), ppls)
    plt.xticks(range(len(bins)), bins, rotation=45, ha="right")
    plt.ylabel("Perplexity")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def compute_nll_for_split(
    split_name: str,
    model: CodeToDocModel,
    dataloader: DataLoader,
    device: torch.device,
    pad_id: int,
    out_dir: str,
    max_batches: Optional[int],
    per_example_limit: int,
):
    if max_batches == 0:
        print(f"  Skipping split {split_name} (max_batches=0)")
        return None

    print(f"\nComputing NLL / PPL for split: {split_name}")
    model.eval()

    total_log_prob_doc = 0.0  # sum of log p(doc tokens)
    total_doc_tokens = 0

    # token-level accuracy accumulators
    correct_doc_tokens = 0
    total_doc_tokens_for_acc = 0

    # per-example records (for a subset)
    per_example_records: List[Dict[str, float]] = []

    # length-binned aggregates
    length_bin_sums: Dict[str, Dict[str, float]] = {
        bin_name: {"nll_total": 0.0, "tokens": 0.0}
        for bin_name in LENGTH_BINS
    }

    processed_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(dataloader, desc=f"NLL-{split_name}")
        ):
            if max_batches is not None and batch_idx >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            logits = model(input_ids)  # [B, T, V]
            log_probs = F.log_softmax(logits, dim=-1)

            # Gather log p(y_t | context)
            token_log_probs = log_probs.gather(
                -1, target_ids.unsqueeze(-1)
            ).squeeze(-1)  # [B, T]

            # Mask for docstring tokens (already computed in dataset)
            mask = loss_mask * (target_ids != pad_id).float()  # [B, T]

            token_log_probs_masked = token_log_probs * mask

            batch_log_prob_doc = token_log_probs_masked.sum().item()
            batch_doc_tokens = mask.sum().item()

            total_log_prob_doc += batch_log_prob_doc
            total_doc_tokens += batch_doc_tokens

            # Token-level accuracy on doc tokens
            pred_ids = logits.argmax(dim=-1)  # [B, T]
            correct = ((pred_ids == target_ids) * mask.bool()).sum().item()
            total_for_acc = mask.sum().item()
            correct_doc_tokens += correct
            total_doc_tokens_for_acc += total_for_acc

            # Per-example stats (subset)
            if per_example_limit is None or len(per_example_records) < per_example_limit:
                per_ex_logprob = token_log_probs_masked.sum(dim=-1).cpu().numpy()
                per_ex_tokens = mask.sum(dim=-1).cpu().numpy()
                for lp, tok in zip(per_ex_logprob, per_ex_tokens):
                    tok = float(tok)
                    if tok <= 0:
                        continue
                    per_example_records.append(
                        {
                            "nll_total": float(-lp),
                            "doc_tokens": int(tok),
                            "nll_per_token": float(-lp / tok),
                        }
                    )
                    if per_example_limit is not None and len(per_example_records) >= per_example_limit:
                        break

            # Length-binned stats
            doc_lens = mask.sum(dim=-1).cpu().numpy()
            per_ex_nll_total = (-token_log_probs_masked.sum(dim=-1)).cpu().numpy()
            for L, nll_tot in zip(doc_lens, per_ex_nll_total):
                L = int(L)
                if L <= 0:
                    continue
                for bin_name, (lo, hi) in LENGTH_BINS.items():
                    if lo <= L <= hi:
                        length_bin_sums[bin_name]["nll_total"] += float(nll_tot)
                        length_bin_sums[bin_name]["tokens"] += float(L)
                        break

            processed_batches += 1

    if total_doc_tokens == 0:
        print(f"  No doc tokens found for split {split_name} - skipping metrics.")
        return None

    avg_nll = -total_log_prob_doc / total_doc_tokens
    ppl = math.exp(avg_nll)

    if total_doc_tokens_for_acc > 0:
        token_accuracy = correct_doc_tokens / total_doc_tokens_for_acc
    else:
        token_accuracy = None

    # Save split-level summary
    split_summary = {
        "split": split_name,
        "avg_nll_doc_tokens": avg_nll,
        "perplexity_doc_tokens": ppl,
        "total_doc_tokens": int(total_doc_tokens),
        "token_accuracy_doc_tokens": token_accuracy,
        "processed_batches": processed_batches,
    }
    summary_path = os.path.join(out_dir, f"nll_summary_{split_name}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(split_summary, f, indent=2)

    # Save per-example CSV
    per_example_path = os.path.join(out_dir, f"per_example_nll_{split_name}.csv")
    with open(per_example_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["nll_total", "doc_tokens", "nll_per_token"]
        )
        writer.writeheader()
        for row in per_example_records:
            writer.writerow(row)

    # Save length-binned CSV
    length_bin_path = os.path.join(out_dir, f"length_binned_nll_{split_name}.csv")
    with open(length_bin_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "length_bin",
                "min_len",
                "max_len",
                "avg_nll_per_token",
                "perplexity",
                "total_tokens",
            ],
        )
        writer.writeheader()
        for bin_name, (lo, hi) in LENGTH_BINS.items():
            tokens = length_bin_sums[bin_name]["tokens"]
            nll_total = length_bin_sums[bin_name]["nll_total"]
            if tokens > 0:
                avg_nll_bin = nll_total / tokens
                ppl_bin = math.exp(avg_nll_bin)
            else:
                avg_nll_bin = None
                ppl_bin = None
            writer.writerow(
                {
                    "length_bin": bin_name,
                    "min_len": lo,
                    "max_len": hi,
                    "avg_nll_per_token": avg_nll_bin,
                    "perplexity": ppl_bin,
                    "total_tokens": tokens,
                }
            )

    return split_summary


def compute_likelihood_metrics(
    model: CodeToDocModel,
    loaders_by_split: Dict[str, DataLoader],
    device: torch.device,
    pad_id: int,
    out_dir: str,
):
    print("Section 2: Likelihood-based metrics (NLL / PPL)")

    all_summaries: Dict[str, Dict] = {}
    for split_name, loader in loaders_by_split.items():
        max_batches = NLL_MAX_BATCHES_PER_SPLIT.get(split_name, None)
        summary = compute_nll_for_split(
            split_name=split_name,
            model=model,
            dataloader=loader,
            device=device,
            pad_id=pad_id,
            out_dir=out_dir,
            max_batches=max_batches,
            per_example_limit=PER_EXAMPLE_MAX_SAMPLES,
        )
        if summary is not None:
            all_summaries[split_name] = summary

    with open(
        os.path.join(out_dir, "nll_overview.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(all_summaries, f, indent=2)

    # Simple histograms & scatter plots for val & test per-example NLL
    for split in ["validation", "test"]:
        per_example_path = os.path.join(out_dir, f"per_example_nll_{split}.csv")
        if os.path.exists(per_example_path):
            plot_nll_histogram(
                per_example_path,
                os.path.join(out_dir, f"nll_hist_{split}.png"),
                f"{split.capitalize()} per-token NLL distribution",
            )
            plot_nll_vs_length(
                per_example_path,
                os.path.join(out_dir, f"nll_vs_length_{split}.png"),
                f"{split.capitalize()} NLL vs doc length",
            )
        length_csv = os.path.join(out_dir, f"length_binned_nll_{split}.csv")
        if os.path.exists(length_csv):
            plot_length_bin_ppl(
                length_csv,
                os.path.join(out_dir, f"length_bin_ppl_{split}.png"),
                f"{split.capitalize()} PPL by doc length bin",
            )


# 2b. Calibration / reliability diagrams

def compute_and_plot_reliability_diagram(
    model: CodeToDocModel,
    dataloader: DataLoader,
    device: torch.device,
    pad_id: int,
    out_dir: str,
    split_name: str,
    num_bins: int = 10,
    max_batches: Optional[int] = 100,
):
    print(f"\n  Computing reliability diagram for {split_name}...")

    model.eval()
    bin_correct = [0 for _ in range(num_bins)]
    bin_total = [0 for _ in range(num_bins)]
    bin_conf_sum = [0.0 for _ in range(num_bins)]

    with torch.no_grad():
        for b_idx, batch in enumerate(tqdm(dataloader, desc=f"Calib-{split_name}")):
            if max_batches is not None and b_idx >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)
            loss_mask = batch["loss_mask"].to(device)

            logits = model(input_ids)  # [B, T, V]
            probs = F.softmax(logits, dim=-1)  # [B, T, V]

            pred_ids = probs.argmax(dim=-1)  # [B, T]
            confs, _ = probs.max(dim=-1)     # [B, T]

            mask = loss_mask * (target_ids != pad_id).float()

            confs_flat = confs.view(-1)
            preds_flat = pred_ids.view(-1)
            targets_flat = target_ids.view(-1)
            mask_flat = mask.view(-1) > 0.5

            confs_used = confs_flat[mask_flat]
            preds_used = preds_flat[mask_flat]
            targets_used = targets_flat[mask_flat]

            if confs_used.numel() == 0:
                continue

            for c, p, t in zip(confs_used, preds_used, targets_used):
                c_val = float(c.item())
                bin_idx = min(num_bins - 1, int(c_val * num_bins))
                bin_conf_sum[bin_idx] += c_val
                bin_total[bin_idx] += 1
                if p.item() == t.item():
                    bin_correct[bin_idx] += 1

    bin_acc: List[float] = []
    bin_conf: List[float] = []
    bin_frac: List[float] = []

    total_points = sum(bin_total) if bin_total else 0
    if total_points == 0:
        print("  No doc tokens for calibration; skipping.")
        return

    for i in range(num_bins):
        if bin_total[i] == 0:
            bin_acc.append(0.0)
            bin_conf.append((i + 0.5) / num_bins)
            bin_frac.append(0.0)
        else:
            bin_acc.append(bin_correct[i] / bin_total[i])
            bin_conf.append(bin_conf_sum[i] / bin_total[i])
            bin_frac.append(bin_total[i] / total_points)

    # Reliability diagram
    plt.figure()
    plt.plot(bin_conf, bin_acc, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], "--", label="Perfect")
    plt.xlabel("Confidence", fontsize=14)
    plt.ylabel("Empirical accuracy", fontsize=14)
    plt.title(f"Reliability diagram ({split_name})", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"reliability_{split_name}.png"))
    plt.close()

    # Histogram of counts per bin
    plt.figure()
    plt.bar(
        [ (i + 0.5) / num_bins for i in range(num_bins) ],
        bin_frac,
        width=1.0 / num_bins,
    )
    plt.xlabel("Confidence bin", fontsize=14)
    plt.ylabel("Fraction of tokens", fontsize=14)
    plt.title(f"Token confidence distribution ({split_name})", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"confidence_hist_{split_name}.png"))
    plt.close()


# 3. Text-generation metrics: BLEU, ROUGE, METEOR, chrF, BERTScore/BLEURT

def plot_text_metric_bars(summary_json: str, out_path: str):
    with open(summary_json, encoding="utf-8") as f:
        metrics = json.load(f)

    labels: List[str] = []
    values: List[float] = []

    # Collect only scalar metrics
    for key in ["bleu", "meteor", "chrf", "bertscore_f1", "bleurt_mean"]:
        if key in metrics and metrics[key] is not None:
            labels.append(key)
            values.append(float(metrics[key]))

    if not labels:
        return

    plt.figure()
    plt.bar(range(len(labels)), values)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("Score")
    plt.title("Text generation metrics (test subset)")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def compute_text_generation_metrics(
    model: CodeToDocModel,
    tokenizer: Tokenizer,
    test_dataset,
    device: torch.device,
    out_dir: str,
    num_samples: int,
):
    print("Section 3: Text-based generation metrics")

    num_samples = min(num_samples, len(test_dataset))
    indices = random.sample(range(len(test_dataset)), k=num_samples)

    print(f"Generating docstrings for {num_samples} random test examples...")
    codes: List[str] = []
    refs: List[str] = []
    preds: List[str] = []

    for idx in tqdm(indices, desc="Generating for text metrics"):
        ex = test_dataset[int(idx)]
        code = ex["func_code_string"]
        ref = ex["func_documentation_string"]
        pred = generate_greedy(
            model,
            tokenizer,
            code_string=code,
            max_new_tokens=MAX_NEW_TOKENS_GENERATION,
            device=str(device),
        )
        codes.append(code)
        refs.append(ref)
        preds.append(pred)

    # Save samples for inspection
    samples_path = os.path.join(out_dir, "sample_predictions.csv")
    with open(samples_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "code", "reference", "prediction"]
        )
        writer.writeheader()
        for i, (c, r, p) in enumerate(zip(codes, refs, preds)):
            writer.writerow(
                {
                    "id": i,
                    "code": c,
                    "reference": r,
                    "prediction": p,
                }
            )

    metrics_summary: Dict[str, object] = {}

    # BLEU via torchmetrics (already used in train.py)
    if HAS_TORCHMETRICS:
        print("  Computing BLEU (torchmetrics)...")
        bleu_metric = BLEUScore()
        # torchmetrics expects list[str] and list[list[str]]
        bleu_value = bleu_metric(preds, [[r] for r in refs]).item()
        metrics_summary["bleu"] = bleu_value
    else:
        print("  torchmetrics not installed, skipping BLEU via torchmetrics.")

    # HuggingFace evaluate (ROUGE, METEOR, chrF, BERTScore, BLEURT)
    try:
        import evaluate  # type: ignore

        print("  Loading ROUGE / METEOR / chrF from evaluate...")
        # TODO Apparently need to install dependency libraries [absl rouge_score nltk]
        # and they dont come packaged with the huggingface evaluate module ? ?
        rouge = evaluate.load("rouge")
        meteor = evaluate.load("meteor")
        chrf = evaluate.load("chrf")

        rouge_scores = rouge.compute(predictions=preds, references=refs)
        metrics_summary["rouge"] = rouge_scores

        meteor_score = meteor.compute(predictions=preds, references=refs)["meteor"]
        metrics_summary["meteor"] = meteor_score

        chrf_score = chrf.compute(predictions=preds, references=refs)["score"]
        metrics_summary["chrf"] = chrf_score

        if USE_HEAVY_SEMANTIC_METRICS:
            try:
                print("  Computing BERTScore...")
                bertscore = evaluate.load("bertscore")
                bert_res = bertscore.compute(
                    predictions=preds,
                    references=refs,
                    lang="en",
                )
                avg_f1 = float(sum(bert_res["f1"]) / len(bert_res["f1"]))
                metrics_summary["bertscore_f1"] = avg_f1
            except Exception as e:
                print(f"  Skipping BERTScore (evaluate load failed): {e}")

            try:
                print("  Computing BLEURT...")
                bleurt = evaluate.load("bleurt", "bleurt-base-128")
                bleurt_res = bleurt.compute(
                    predictions=preds,
                    references=refs,
                )
                metrics_summary["bleurt_mean"] = float(
                    sum(bleurt_res["scores"]) / len(bleurt_res["scores"])
                )
            except Exception as e:
                print(f"  Skipping BLEURT (evaluate load failed): {e}")

    except Exception as e:
        print(f"  'evaluate' not available or failed, skipping ROUGE/METEOR/chrF/BERTScore/BLEURT: {e}")

    summary_path = os.path.join(out_dir, "text_metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    plot_text_metric_bars(summary_path, os.path.join(out_dir, "text_metrics_bar.png"))


# 4. Entropy statistics + plots

def compute_entropy_stats(
    model: CodeToDocModel,
    dataloader: DataLoader,
    device: torch.device,
    out_dir: str,
    max_doc_tokens: int,
):
    print("Section 4: Entropy statistics")

    model.eval()
    entropies: List[float] = []
    rel_positions: List[float] = []  # relative positions in the doc (0..1) .
    doc_tokens_seen = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Entropy"):
            input_ids = batch["input_ids"].to(device)
            loss_mask = batch["loss_mask"].to(device)  # 1 on doc tokens

            logits = model(input_ids)
            probs = F.softmax(logits, dim=-1)

            B, T, V = probs.shape
            # For each sequence, compute positions of doc tokens
            for b in range(B):
                mask_b = loss_mask[b] > 0.5        # [T]
                if mask_b.sum().item() == 0:
                    continue

                probs_b = probs[b][mask_b]         # [L_doc, V]
                L_doc = probs_b.size(0)

                # cap if we exceed
                if doc_tokens_seen + L_doc > max_doc_tokens:
                    L_doc = max_doc_tokens - doc_tokens_seen
                    probs_b = probs_b[:L_doc]

                ent_b = (-probs_b * (probs_b + 1e-12).log()).sum(dim=-1)
                entropies.extend(ent_b.cpu().tolist())

                rel_pos_b = torch.linspace(0.0, 1.0, steps=L_doc)
                rel_positions.extend(rel_pos_b.cpu().tolist())

                doc_tokens_seen += L_doc
                if doc_tokens_seen >= max_doc_tokens:
                    break

            if doc_tokens_seen >= max_doc_tokens:
                break

    if not entropies:
        print("  No doc tokens encountered for entropy computation.")
        return

    entropies_tensor = torch.tensor(entropies)
    mean_h = float(entropies_tensor.mean().item())
    std_h = float(entropies_tensor.std(unbiased=False).item())
    min_h = float(entropies_tensor.min().item())
    max_h = float(entropies_tensor.max().item())

    summary = {
        "num_doc_tokens": int(len(entropies)),
        "entropy_mean": mean_h,
        "entropy_std": std_h,
        "entropy_min": min_h,
        "entropy_max": max_h,
    }

    with open(os.path.join(out_dir, "entropy_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Histogram
    plt.figure()
    plt.hist(entropies, bins=50)
    plt.title("Predictive entropy over doc tokens", fontsize=16)
    plt.xlabel("Entropy (nats)", fontsize=14)
    plt.ylabel("Frequency", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_histogram.png"))
    plt.close()

    # Entropy vs relative position (smoothed)
    rel_positions_tensor = torch.tensor(rel_positions)
    num_bins = 20
    bins = torch.linspace(0.0, 1.0, steps=num_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    avg_ent_per_bin: List[float] = []
    for i in range(num_bins):
        mask = (rel_positions_tensor >= bins[i]) & (rel_positions_tensor < bins[i+1])
        if mask.sum().item() == 0:
            avg_ent_per_bin.append(float("nan"))
        else:
            avg_ent_per_bin.append(float(entropies_tensor[mask].mean().item()))

    plt.figure()
    plt.plot(bin_centers.numpy(), avg_ent_per_bin, marker="o")
    plt.xlabel("Relative position in docstring", fontsize=14)
    plt.ylabel("Avg entropy (nats)", fontsize=14)
    plt.title("Entropy vs relative doc position", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_vs_position.png"))
    plt.close()


# 6. Throughput, latency, memory footprint, GPU detection + plots

def detect_hardware(device: torch.device) -> Dict[str, object]:
    info: Dict[str, object] = {
        "device_type": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "multi_processor_count": int(props.multi_processor_count),
                "cuda_capability": f"{props.major}.{props.minor}",
            }
        )
    elif device.type == "mps":
        info["name"] = "Apple MPS (Metal Performance Shaders)"
    else:
        info["name"] = "CPU"
    return info


def benchmark_throughput(
    model: CodeToDocModel,
    dataloader: DataLoader,
    device: torch.device,
    pad_id: int,
    num_warmup: int,
    num_measure: int,
):
    model.eval()
    it = iter(dataloader)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dataloader)
                batch = next(it)
            input_ids = batch["input_ids"].to(device)
            _ = model(input_ids)

    # Measure
    examples = 0
    tokens = 0
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_measure):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dataloader)
                batch = next(it)

            input_ids = batch["input_ids"].to(device)
            logits = model(input_ids)  # noqa: F841

            examples += input_ids.size(0)
            tokens += (batch["input_ids"] != pad_id).sum().item()
    elapsed = time.perf_counter() - start
    if elapsed == 0 or examples == 0:
        return None

    throughput = {
        "examples_per_second": examples / elapsed,
        "tokens_per_second": tokens / elapsed,
        "avg_latency_per_example_seconds": elapsed / examples,
        "measured_examples": examples,
        "measured_tokens": tokens,
        "elapsed_seconds": elapsed,
    }
    return throughput


def benchmark_generation_latency(
    model: CodeToDocModel,
    tokenizer: Tokenizer,
    test_dataset,
    device: torch.device,
    num_runs: int = 30,
):
    """Measure latency for greedy docstring generation on single examples."""
    if len(test_dataset) == 0:
        return None

    indices = random.sample(range(len(test_dataset)), k=min(num_runs, len(test_dataset)))
    times: List[float] = []

    for idx in indices:
        ex = test_dataset[int(idx)]
        code = ex["func_code_string"]

        start = time.perf_counter()
        _ = generate_greedy(
            model,
            tokenizer,
            code_string=code,
            max_new_tokens=MAX_NEW_TOKENS_GENERATION,
            device=str(device),
        )
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    if not times:
        return None

    return {
        "num_runs": len(times),
        "mean_latency_seconds": float(sum(times) / len(times)),
        "min_latency_seconds": float(min(times)),
        "max_latency_seconds": float(max(times)),
    }


def compute_memory_footprint(
    model: CodeToDocModel,
    dataloader: DataLoader,
    device: torch.device,
    pad_id: int,
):
    num_params = sum(p.numel() for p in model.parameters())
    param_mem_bytes = num_params * 4  # assumed float32

    mem_info: Dict[str, object] = {
        "num_parameters": int(num_params),
        "parameter_memory_bytes": int(param_mem_bytes),
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        # Run a few batches to get a realistic peak allocation.
        model.eval()
        it = iter(dataloader)
        with torch.no_grad():
            for _ in range(10):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dataloader)
                    batch = next(it)
                input_ids = batch["input_ids"].to(device)
                _ = model(input_ids)

        peak_mem = torch.cuda.max_memory_allocated(device)
        mem_info["peak_memory_allocated_bytes"] = int(peak_mem)

    return mem_info


def plot_tokens_per_second_vs_seq_len(
    model: CodeToDocModel,
    device: torch.device,
    out_dir: str,
    pad_id: int,
    batch_size: int = 32,
    seq_lengths: Tuple[int, ...] = (64, 128, 256, 512),
):
    model.eval()
    tps: List[float] = []

    with torch.no_grad():
        for L in seq_lengths:
            input_ids = torch.full(
                (batch_size, L),
                fill_value=pad_id,
                dtype=torch.long,
                device=device,
            )
            # simple "non-pad" tokens in first half
            if L > 1:
                input_ids[:, : (L // 2)] = 1

            # warmup
            _ = model(input_ids)

            start = time.perf_counter()
            _ = model(input_ids)
            elapsed = time.perf_counter() - start

            tokens = batch_size * L
            tps.append(tokens / elapsed if elapsed > 0 else 0.0)

    plt.figure()
    plt.plot(list(seq_lengths), tps, marker="o", linestyle="")
    plt.xlabel("Sequence length")
    plt.ylabel("Tokens / second (approx)")
    plt.title("Throughput vs sequence length")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "throughput_vs_seq_len.png"))
    plt.close()


def compute_performance_metrics(
    model: CodeToDocModel,
    tokenizer: Tokenizer,
    splits,
    loaders_by_split: Dict[str, DataLoader],
    device: torch.device,
    pad_id: int,
    out_dir: str,
):
    print("Section 6: Throughput, latency, memory, GPU detection")

    hardware_info = detect_hardware(device)
    with open(os.path.join(out_dir, "hardware_info.json"), "w", encoding="utf-8") as f:
        json.dump(hardware_info, f, indent=2)

    # Use validation loader as a representative workload for throughput/memory
    val_loader = loaders_by_split["validation"]

    throughput = benchmark_throughput(
        model=model,
        dataloader=val_loader,
        device=device,
        pad_id=pad_id,
        num_warmup=THROUGHPUT_WARMUP_BATCHES,
        num_measure=THROUGHPUT_MEASURE_BATCHES,
    )
    if throughput is not None:
        with open(
            os.path.join(out_dir, "throughput_latency.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(throughput, f, indent=2)

    # Generation latency, test split
    gen_latency = benchmark_generation_latency(
        model=model,
        tokenizer=tokenizer,
        test_dataset=splits["test"],
        device=device,
        num_runs=30,
    )
    if gen_latency is not None:
        with open(
            os.path.join(out_dir, "generation_latency.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(gen_latency, f, indent=2)

    # Memory footprint (params + peak runtime)
    mem_info = compute_memory_footprint(
        model=model,
        dataloader=val_loader,
        device=device,
        pad_id=pad_id,
    )
    with open(os.path.join(out_dir, "memory_footprint.json"), "w", encoding="utf-8") as f:
        json.dump(mem_info, f, indent=2)

    # Throughput vs seq length
    plot_tokens_per_second_vs_seq_len(
        model=model,
        device=device,
        out_dir=out_dir,
        pad_id=pad_id,
        batch_size=PERF_BATCH_SIZE,
        seq_lengths=range(16, 512, 4),
    )



def main():
    random.seed(42)
    torch.manual_seed(42)

    out_dirs = make_output_dirs()
    device = get_device()
    print(f"Using device: {device}")

    # Load tokenizer and model
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        raise ValueError("Tokenizer does not contain a [PAD] token.")

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    model = load_model(CHECKPOINT_PATH, device)


    # 1. Model-level stats (no dataset needed)
    # 2. Likelihood-based metrics
    # 2b. Calibration diagram on test split
    # 3. Text metrics (BLEU, ROUGE, METEOR, chrF, BERTScore/BLEURT)
    # 4. Entropy statistics (on test split)
    # 6. Performance metrics


    compute_model_level_stats(model, out_dirs["model_stats"])

    # Load & filter dataset (TVT)
    splits = load_and_filter_splits(tokenizer)

    # Make dataloaders for the splits we care about
    loaders_by_split: Dict[str, DataLoader] = {}
    for split_name in ["train", "validation", "test"]:
        _, dl = make_dataloader(splits[split_name], tokenizer, EVAL_BATCH_SIZE, device)
        loaders_by_split[split_name] = dl

    compute_likelihood_metrics(
        model=model,
        loaders_by_split=loaders_by_split,
        device=device,
        pad_id=pad_id,
        out_dir=out_dirs["likelihood_metrics"],
    )

    compute_and_plot_reliability_diagram(
        model=model,
        dataloader=loaders_by_split["test"],
        device=device,
        pad_id=pad_id,
        out_dir=out_dirs["likelihood_metrics"],
        split_name="test",
        num_bins=10,
        max_batches=100,
    )

    compute_text_generation_metrics(
        model=model,
        tokenizer=tokenizer,
        test_dataset=splits["test"],
        device=device,
        out_dir=out_dirs["text_metrics"],
        num_samples=GEN_METRICS_NUM_SAMPLES,
    )

    compute_entropy_stats(
        model=model,
        dataloader=loaders_by_split["test"],
        device=device,
        out_dir=out_dirs["entropy_stats"],
        max_doc_tokens=ENTROPY_MAX_DOC_TOKENS,
    )

    compute_performance_metrics(
        model=model,
        tokenizer=tokenizer,
        splits=splits,
        loaders_by_split=loaders_by_split,
        device=device,
        pad_id=pad_id,
        out_dir=out_dirs["performance"],
    )

    print("\nAll analytics completed.")


if __name__ == "__main__":
    main()
