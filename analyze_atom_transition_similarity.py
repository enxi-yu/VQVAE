"""Analyze whether changed VQ atoms are highly similar codebook neighbors."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from finetune_denoise_vqvae_vil import (
    VILFrameDataset,
    random_pixel_noise,
    random_relative_noise,
)
from models import VQVAE


ROOT = Path(__file__).resolve().parent
MODELS = [
    ("baseline", ROOT / "model300 (1).pt"),
    ("denoise", ROOT / "results" / "vqvae_denoise_vil_conservative" / "model_epoch_1.pt"),
    ("patch_v2", ROOT / "results" / "vqvae_patch_sensitive_v2" / "model_epoch_1.pt"),
    ("atom_v3", ROOT / "results" / "vqvae_atom_aware_v3" / "model_epoch_1.pt"),
]
PERTURBATIONS = [
    ("relative_1pct_pixels_pm1pct", "relative", 0.01, 1.0),
    ("relative_5pct_pixels_pm1pct", "relative", 0.05, 1.0),
    ("relative_100pct_pixels_pm1pct", "relative", 1.0, 1.0),
    ("relative_1pct_pixels_pm5pct", "relative", 0.01, 5.0),
    ("relative_5pct_pixels_pm5pct", "relative", 0.05, 5.0),
    ("relative_100pct_pixels_pm5pct", "relative", 1.0, 5.0),
    ("absolute_1pct_pixels_pm1", "absolute", 0.01, 1.0),
    ("absolute_5pct_pixels_pm1", "absolute", 0.05, 1.0),
    ("absolute_100pct_pixels_pm1", "absolute", 1.0, 1.0),
    ("absolute_1pct_pixels_pm2", "absolute", 0.01, 2.0),
    ("absolute_5pct_pixels_pm2", "absolute", 0.05, 2.0),
    ("absolute_100pct_pixels_pm2", "absolute", 1.0, 2.0),
]


def create_model(path, device):
    model = VQVAE(
        in_channels=1, hid_channels_1=128, hid_channels_2=512,
        out_channels=256, down_samples=3, num_groups=16,
        num_atoms=512, num_dims=256, beta=0.25,
    ).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def empty_stats():
    return {
        "total": 0, "unchanged": 0, "changed": 0,
        "top1": 0, "top3": 0, "top5": 0, "p95": 0,
        "similarities": [], "transitions": Counter(),
    }


def summarize(model_name, perturbation, stats, p99_threshold):
    total = max(stats["total"], 1)
    changed = max(stats["changed"], 1)
    similarities = np.asarray(stats["similarities"], dtype=np.float32)
    quantiles = np.quantile(similarities, [0.1, 0.25, 0.5, 0.75, 0.9]) if len(similarities) else np.zeros(5)
    row = {
        "model": model_name,
        "perturbation": perturbation,
        "total_atoms": stats["total"],
        "changed_atoms": stats["changed"],
        "hard_consistency": stats["unchanged"] / total,
        "soft_atom_consistency": (
            stats["unchanged"] + float(similarities.sum())
        ) / total,
        "changed_mean_cosine": float(similarities.mean()) if len(similarities) else 1.0,
        "changed_q10_cosine": float(quantiles[0]),
        "changed_q25_cosine": float(quantiles[1]),
        "changed_median_cosine": float(quantiles[2]),
        "changed_q75_cosine": float(quantiles[3]),
        "changed_q90_cosine": float(quantiles[4]),
        "changed_top1_neighbor_rate": stats["top1"] / changed,
        "changed_top3_neighbor_rate": stats["top3"] / changed,
        "changed_top5_neighbor_rate": stats["top5"] / changed,
        "p99_cosine_threshold": p99_threshold,
        "changed_above_p99_rate": stats["p95"] / changed,
        "effective_top1_consistency": (stats["unchanged"] + stats["top1"]) / total,
        "effective_top3_consistency": (stats["unchanged"] + stats["top3"]) / total,
        "effective_top5_consistency": (stats["unchanged"] + stats["top5"]) / total,
        "effective_p99_consistency": (stats["unchanged"] + stats["p95"]) / total,
        "top_transitions": "; ".join(
            f"{source}->{target}:{count}"
            for (source, target), count in stats["transitions"].most_common(10)
        ),
    }
    return row


def write_markdown(path, rows):
    lines = [
        "# 微小像素扰动下的 Atom 转移相似度分析", "",
        "硬一致率只把编号完全相同视为一致。本报告进一步检查编号改变后，新旧 Atom 是否仍是 codebook 中的高相似邻居。", "",
        "- 软 Atom 一致率：编号不变记为 1；编号变化按新旧 Atom 的余弦相似度计分，再对全部位置求平均。",
        "- Top-k 有效一致率：编号相同，或新 Atom 属于原 Atom 的 Top-k 余弦相似邻居。",
        "- P99 有效一致率：编号相同，或新旧 Atom 相似度超过全部不同 Atom 对的第 99 百分位。",
        "- 这些指标是补充指标，不能完全代替重构和局部结构评价。", "",
    ]
    for model in [item[0] for item in MODELS]:
        lines += [f"## {model}", "", "| 扰动 | 硬一致率 | 软 Atom 一致率 | 变化 Atom 平均余弦 | Top-1 有效一致率 | Top-3 有效一致率 | Top-5 有效一致率 | P99 有效一致率 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["model"] != model:
                continue
            lines.append(
                f"| {row['perturbation']} | {row['hard_consistency']:.4%} | "
                f"{row['soft_atom_consistency']:.4%} | {row['changed_mean_cosine']:.4f} | "
                f"{row['effective_top1_consistency']:.4%} | "
                f"{row['effective_top3_consistency']:.4%} | {row['effective_top5_consistency']:.4%} | "
                f"{row['effective_p99_consistency']:.4%} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-frames", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="results/atom_transition_similarity")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    models = [(name, create_model(path, device)) for name, path in MODELS]
    embedding = F.normalize(models[0][1]._vq_layer.embedding.weight.detach(), dim=1)
    cosine_matrix = embedding @ embedding.t()
    off_diagonal = cosine_matrix[~torch.eye(len(embedding), dtype=torch.bool, device=device)]
    p99_threshold = float(torch.quantile(off_diagonal, 0.99).item())
    neighbor_order = cosine_matrix.masked_fill(
        torch.eye(len(embedding), dtype=torch.bool, device=device), -float("inf")
    ).topk(5, dim=1).indices
    top1 = torch.zeros((512, 512), dtype=torch.bool, device=device)
    top3 = torch.zeros_like(top1)
    top5 = torch.zeros_like(top1)
    sources = torch.arange(512, device=device).unsqueeze(1)
    top1[sources, neighbor_order[:, :1]] = True
    top3[sources, neighbor_order[:, :3]] = True
    top5[sources, neighbor_order[:, :5]] = True

    dataset = VILFrameDataset(ROOT / "data" / "vil_val.h5", args.max_frames, seed=42)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    stats = {(model, spec[0]): empty_stats() for model, _ in MODELS for spec in PERTURBATIONS}
    torch.manual_seed(1042)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1042)

    for batch_index, clean in enumerate(loader):
        clean = clean.to(device)
        perturbed = {}
        for name, kind, ratio, amount in PERTURBATIONS:
            if kind == "relative":
                perturbed[name] = random_relative_noise(clean, ratio, amount)
            else:
                perturbed[name] = random_pixel_noise(clean, ratio, amount)
        for model_name, model in models:
            clean_atoms = model.encode_to_indices(clean)
            for perturbation, changed_images in perturbed.items():
                changed_atoms = model.encode_to_indices(changed_images)
                changed_mask = clean_atoms != changed_atoms
                source = clean_atoms[changed_mask]
                target = changed_atoms[changed_mask]
                item = stats[(model_name, perturbation)]
                item["total"] += clean_atoms.numel()
                item["changed"] += int(changed_mask.sum().item())
                item["unchanged"] += int((~changed_mask).sum().item())
                if len(source):
                    similarities = cosine_matrix[source, target]
                    item["similarities"].extend(similarities.cpu().tolist())
                    item["top1"] += int(top1[source, target].sum().item())
                    item["top3"] += int(top3[source, target].sum().item())
                    item["top5"] += int(top5[source, target].sum().item())
                    item["p95"] += int((similarities >= p99_threshold).sum().item())
                    item["transitions"].update(zip(source.cpu().tolist(), target.cpu().tolist()))
        if (batch_index + 1) % 10 == 0:
            print(f"Processed {min((batch_index + 1) * args.batch_size, len(dataset))}/{len(dataset)}", flush=True)

    rows = [summarize(model, perturbation, stats[(model, perturbation)], p99_threshold)
            for model, _ in MODELS for perturbation, _, _, _ in PERTURBATIONS]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    write_markdown(output_dir / "summary.md", rows)
    print(f"P99 codebook cosine threshold: {p99_threshold:.6f}")
    print(f"Finished: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
