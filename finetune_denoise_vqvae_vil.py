"""Fine-tune the existing VQ-VAE to ignore small pixel perturbations.

The model receives a perturbed VIL frame and reconstructs the clean frame.
An encoder-feature consistency loss additionally keeps clean/noisy latents close.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import VQVAE


class VILFrameDataset(Dataset):
    """Lazy H5 reader that exposes individual IN frames as [1, H, W] tensors."""

    def __init__(self, path, max_frames=0, seed=42):
        self.path = str(Path(path).resolve())
        self._file = None
        self._dataset = None
        with h5py.File(self.path, "r") as handle:
            if "IN" not in handle:
                raise KeyError(f"IN dataset not found in {self.path}")
            sample_count, _, _, frame_count = handle["IN"].shape

        total = sample_count * frame_count
        if max_frames and max_frames < total:
            rng = np.random.default_rng(seed)
            self.flat_indices = np.sort(
                rng.choice(total, size=max_frames, replace=False)
            ).tolist()
        else:
            self.flat_indices = list(range(total))
        self.frame_count = frame_count

    def _open(self):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
            self._dataset = self._file["IN"]

    def __len__(self):
        return len(self.flat_indices)

    def __getitem__(self, index):
        self._open()
        flat_index = self.flat_indices[index]
        sample_index, frame_index = divmod(flat_index, self.frame_count)
        image = np.asarray(
            self._dataset[sample_index, :, :, frame_index], dtype=np.float32
        )
        return torch.from_numpy(image / 255.0).unsqueeze(0)

    def __del__(self):
        if self._file is not None:
            self._file.close()


def random_pixel_noise(images, ratio, magnitude):
    mask = torch.rand_like(images) < ratio
    signs = torch.where(
        torch.rand_like(images) < 0.5,
        -torch.ones_like(images),
        torch.ones_like(images),
    )
    return (images + mask * signs * (magnitude / 255.0)).clamp(0, 1)


def random_relative_noise(images, ratio, percent):
    """Change selected pixels by +/- a percentage of their own value."""
    mask = torch.rand_like(images) < ratio
    signs = torch.where(
        torch.rand_like(images) < 0.5,
        -torch.ones_like(images),
        torch.ones_like(images),
    )
    scale = 1.0 + mask * signs * (percent / 100.0)
    return (images * scale).clamp(0, 1)


def gaussian_noise(images, sigma):
    return (images + torch.randn_like(images) * (sigma / 255.0)).clamp(0, 1)


def brightness_shift(images, amount):
    return (images + amount / 255.0).clamp(0, 1)


def make_patch_changes(images, latent_height, latent_width, settings):
    """Change the brightest aligned patch and return its latent-space mask."""
    changed = images.clone()
    latent_mask = torch.zeros(
        (len(images), 1, latent_height, latent_width),
        dtype=torch.bool,
        device=images.device,
    )
    input_height, input_width = images.shape[-2:]
    stride_y = input_height // latent_height
    stride_x = input_width // latent_width
    if stride_y != stride_x:
        raise ValueError("Patch-aware training expects equal horizontal/vertical stride")
    latent_stride = stride_y

    sizes = settings.get("sizes", [8, 16, 32])
    percents = settings.get("percents", [1.0, 2.0])
    for batch_index in range(len(images)):
        patch_size = int(random.choice(sizes))
        percent = float(random.choice(percents))
        direction = random.choice((-1.0, 1.0))
        if patch_size % latent_stride:
            raise ValueError(
                f"Patch size {patch_size} must be divisible by latent stride {latent_stride}"
            )

        # Match the original robustness experiment: brightest non-overlapping patch.
        patch_means = F.avg_pool2d(
            images[batch_index : batch_index + 1],
            kernel_size=patch_size,
            stride=patch_size,
        )
        flat_index = int(patch_means.flatten().argmax().item())
        patch_columns = patch_means.shape[-1]
        patch_row = (flat_index // patch_columns) * patch_size
        patch_col = (flat_index % patch_columns) * patch_size
        factor = 1.0 + direction * percent / 100.0
        changed[
            batch_index,
            :,
            patch_row : patch_row + patch_size,
            patch_col : patch_col + patch_size,
        ] *= factor

        latent_row = patch_row // latent_stride
        latent_col = patch_col // latent_stride
        latent_size = patch_size // latent_stride
        latent_mask[
            batch_index,
            :,
            latent_row : latent_row + latent_size,
            latent_col : latent_col + latent_size,
        ] = True
    return changed.clamp(0, 1), latent_mask


def mixed_perturbation(images, settings):
    """Apply one independently selected weak perturbation to each image."""
    choices = settings["choices"]
    weights = settings.get("weights", [1.0] * len(choices))
    selected = random.choices(range(len(choices)), weights=weights, k=len(images))
    output = images.clone()
    for choice_index in set(selected):
        batch_mask = torch.tensor(
            [item == choice_index for item in selected],
            device=images.device,
            dtype=torch.bool,
        )
        spec = choices[choice_index]
        subset = images[batch_mask]
        kind = spec["type"]
        if kind == "clean":
            changed = subset
        elif kind == "random_pixels":
            changed = random_pixel_noise(
                subset, float(spec["ratio"]), float(spec["magnitude"])
            )
        elif kind == "random_relative":
            changed = random_relative_noise(
                subset, float(spec["ratio"]), float(spec["percent"])
            )
        elif kind == "gaussian":
            changed = gaussian_noise(subset, float(spec["sigma"]))
        elif kind == "brightness":
            amount = random.choice(spec.get("amounts", [-1, 1]))
            changed = brightness_shift(subset, float(amount))
        else:
            raise ValueError(f"Unknown perturbation type: {kind}")
        output[batch_mask] = changed
    return output


def fixed_perturbation(images, spec):
    kind = spec["type"]
    if kind == "random_pixels":
        return random_pixel_noise(images, spec["ratio"], spec["magnitude"])
    if kind == "random_relative":
        return random_relative_noise(images, spec["ratio"], spec["percent"])
    if kind == "gaussian":
        return gaussian_noise(images, spec["sigma"])
    if kind == "brightness":
        return brightness_shift(images, spec["amount"])
    raise ValueError(f"Unknown validation perturbation type: {kind}")


def create_model(model_config, device):
    return VQVAE(**model_config).to(device)


def reconstruction_loss(clean, reconstruction, loss_type):
    if loss_type == "l1":
        return F.l1_loss(reconstruction, clean)
    if loss_type == "mse":
        return F.mse_loss(reconstruction, clean)
    if loss_type == "l1_mse":
        return F.l1_loss(reconstruction, clean) + F.mse_loss(reconstruction, clean)
    raise ValueError("recon_loss must be 'l1', 'mse', or 'l1_mse'")


def codebook_distances(features, embedding_weight):
    """Mean squared distances from BCHW features to every frozen codebook atom."""
    flat = features.permute(0, 2, 3, 1).contiguous()
    dims = features.shape[1]
    return (
        flat.pow(2).sum(dim=-1, keepdim=True)
        + embedding_weight.pow(2).sum(dim=-1)
        - 2.0 * torch.matmul(flat, embedding_weight.t())
    ) / dims


def assigned_and_alternative_distances(distances, assigned_indices):
    """Return distance to assigned atom and nearest different atom."""
    assigned = distances.gather(-1, assigned_indices.unsqueeze(-1)).squeeze(-1)
    alternatives = distances.scatter(
        -1, assigned_indices.unsqueeze(-1), float("inf")
    )
    return assigned, alternatives.min(dim=-1).values


def load_state_dict(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    # Accept both a plain state_dict and a wrapped training checkpoint.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    return checkpoint


def set_conservative_train_mode(model):
    """Train encoder weights without changing BN statistics or frozen modules."""
    model.eval()
    model._encoder.train()
    for module in model._encoder.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def run_train_epoch(model, teacher, loader, optimizer, device, config, max_batches=0):
    set_conservative_train_mode(model)
    teacher.eval()
    totals = {
        "recon": 0.0,
        "vq": 0.0,
        "consistency": 0.0,
        "patch_inside": 0.0,
        "patch_outside": 0.0,
        "atom_noise": 0.0,
        "total": 0.0,
    }
    seen = 0
    for batch_index, clean in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        clean = clean.to(device, non_blocking=True)
        noisy = mixed_perturbation(clean, config["perturbations"])

        # The frozen original model provides a stable target throughout fine-tuning.
        with torch.no_grad():
            clean_features = teacher._encoder(clean)
        noisy_features = model._encoder(noisy)
        quantized, vq_loss, _ = model._vq_layer(noisy_features)
        reconstruction = torch.sigmoid(model._decoder(quantized))

        recon_loss = reconstruction_loss(
            clean, reconstruction, config["train"].get("recon_loss", "l1")
        )
        consistency_loss = F.mse_loss(noisy_features, clean_features.detach())
        patch_inside_loss = torch.zeros((), device=device)
        patch_outside_loss = torch.zeros((), device=device)
        atom_noise_loss = torch.zeros((), device=device)
        patch_config = config.get("patch_training", {})
        if patch_config.get("enabled", False):
            patch_images, patch_mask = make_patch_changes(
                clean,
                noisy_features.shape[-2],
                noisy_features.shape[-1],
                patch_config,
            )
            patch_features = model._encoder(patch_images)
            target_features = clean_features.detach()
            patch_distance = (patch_features - target_features).pow(2).mean(dim=1, keepdim=True)
            noise_distance = (noisy_features - target_features).pow(2).mean(dim=1, keepdim=True)

            inside_count = patch_mask.sum().clamp_min(1)
            outside_mask = ~patch_mask
            outside_count = outside_mask.sum().clamp_min(1)
            loss_type = patch_config.get("loss_type", "feature_triplet")
            if loss_type == "feature_triplet":
                margin = float(patch_config.get("margin", 1e-4))
                patch_inside_loss = (
                    F.relu(noise_distance + margin - patch_distance) * patch_mask
                ).sum() / inside_count
                patch_outside_loss = (
                    patch_distance * outside_mask
                ).sum() / outside_count
            elif loss_type == "atom_margin":
                with torch.no_grad():
                    _, clean_indices = teacher._vq_layer.encode_indices(target_features)
                embedding = model._vq_layer.embedding.weight.detach()
                patch_distances = codebook_distances(patch_features, embedding)
                patch_assigned, patch_alternative = assigned_and_alternative_distances(
                    patch_distances, clean_indices
                )
                noisy_distances = codebook_distances(noisy_features, embedding)
                noisy_assigned, noisy_alternative = assigned_and_alternative_distances(
                    noisy_distances, clean_indices
                )
                switch_margin = float(patch_config.get("switch_margin", 0.0))
                preserve_margin = float(patch_config.get("preserve_margin", 0.0))
                inside_mask = patch_mask.squeeze(1)
                outside_mask_2d = ~inside_mask
                patch_inside_loss = (
                    F.relu(patch_alternative + switch_margin - patch_assigned)
                    * inside_mask
                ).sum() / inside_count
                patch_outside_loss = (
                    F.relu(patch_assigned + preserve_margin - patch_alternative)
                    * outside_mask_2d
                ).sum() / outside_count
                atom_noise_loss = F.relu(
                    noisy_assigned + preserve_margin - noisy_alternative
                ).mean()
            else:
                raise ValueError(
                    "patch_training.loss_type must be 'feature_triplet' or 'atom_margin'"
                )
            patch_loss = patch_inside_loss + (
                float(patch_config.get("outside_weight", 1.0)) * patch_outside_loss
            ) + float(patch_config.get("atom_noise_weight", 0.0)) * atom_noise_loss
        else:
            patch_loss = torch.zeros((), device=device)
        loss = (
            recon_loss
            + config["train"].get("vq_weight", 1.0) * vq_loss
            + config["train"].get("consistency_weight", 0.1) * consistency_loss
            + float(patch_config.get("weight", 1.0)) * patch_loss
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = len(clean)
        seen += batch_size
        for name, value in (
            ("recon", recon_loss),
            ("vq", vq_loss),
            ("consistency", consistency_loss),
            ("patch_inside", patch_inside_loss),
            ("patch_outside", patch_outside_loss),
            ("atom_noise", atom_noise_loss),
            ("total", loss),
        ):
            totals[name] += value.item() * batch_size
    return {name: value / max(seen, 1) for name, value in totals.items()}


@torch.no_grad()
def validate(model, teacher, loader, device, config, max_batches=0):
    model.eval()
    teacher.eval()
    recon_total = 0.0
    baseline_recon_total = 0.0
    seen = 0
    changed = {spec["name"]: 0 for spec in config["validation_perturbations"]}
    atom_count = {spec["name"]: 0 for spec in config["validation_perturbations"]}
    baseline_changed = {
        spec["name"]: 0 for spec in config["validation_perturbations"]
    }

    # A fixed seed makes epoch-to-epoch validation comparable.
    torch.manual_seed(config.get("seed", 42) + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.get("seed", 42) + 1000)

    for batch_index, clean in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        clean = clean.to(device, non_blocking=True)
        clean_recon, _, _ = model(clean)
        baseline_recon, _, _ = teacher(clean)
        recon_total += F.l1_loss(clean_recon, clean, reduction="mean").item() * len(clean)
        baseline_recon_total += (
            F.l1_loss(baseline_recon, clean, reduction="mean").item() * len(clean)
        )
        clean_atoms = model.encode_to_indices(clean)
        baseline_clean_atoms = teacher.encode_to_indices(clean)

        for spec in config["validation_perturbations"]:
            perturbed = fixed_perturbation(clean, spec)
            perturbed_atoms = model.encode_to_indices(perturbed)
            baseline_perturbed_atoms = teacher.encode_to_indices(perturbed)
            changed[spec["name"]] += (clean_atoms != perturbed_atoms).sum().item()
            baseline_changed[spec["name"]] += (
                baseline_clean_atoms != baseline_perturbed_atoms
            ).sum().item()
            atom_count[spec["name"]] += clean_atoms.numel()
        seen += len(clean)

    metrics = {
        "clean_recon_l1": recon_total / max(seen, 1),
        "baseline_clean_recon_l1": baseline_recon_total / max(seen, 1),
    }
    for name in changed:
        change_rate = changed[name] / max(atom_count[name], 1)
        baseline_change_rate = baseline_changed[name] / max(atom_count[name], 1)
        consistency = 1.0 - change_rate
        baseline_consistency = 1.0 - baseline_change_rate
        metrics[f"{name}_atom_change_rate"] = change_rate
        metrics[f"{name}_atom_consistency"] = consistency
        metrics[f"{name}_baseline_atom_consistency"] = baseline_consistency
        metrics[f"{name}_consistency_delta"] = consistency - baseline_consistency
        spec = next(item for item in config["validation_perturbations"] if item["name"] == name)
        if "reference_consistency" in spec:
            reference = float(spec["reference_consistency"])
            metrics[f"{name}_robustness_reference"] = reference
            metrics[f"{name}_reference_delta"] = consistency - reference
    return metrics


def append_csv(path, row):
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one train and one validation batch, then exit without saving.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    seed = config.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    train_dataset = VILFrameDataset(
        config["data"]["train_h5"], config["data"].get("max_train_frames", 0), seed
    )
    val_dataset = VILFrameDataset(
        config["data"]["val_h5"], config["data"].get("max_val_frames", 0), seed + 1
    )
    loader_options = dict(
        batch_size=config["data"].get("batch_size", 16),
        num_workers=config["data"].get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    print(f"Train frames: {len(train_dataset):,}; validation frames: {len(val_dataset):,}")

    model = create_model(config["model"], device)
    teacher = create_model(config["model"], device)
    checkpoint_path = Path(config["train"]["pretrained_checkpoint"])
    pretrained_state = load_state_dict(checkpoint_path, device)
    model.load_state_dict(pretrained_state)
    teacher.load_state_dict(pretrained_state)
    print(f"Loaded: {checkpoint_path.resolve()}")
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model._encoder.parameters():
        parameter.requires_grad_(True)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    print(
        "Conservative fine-tuning: encoder weights only; "
        "decoder, codebook, teacher, and BN statistics are frozen."
    )
    optimizer = torch.optim.Adam(
        trainable_parameters, lr=config["train"].get("lr", 1e-6)
    )

    max_batches = 1 if args.smoke_test else 0
    epochs = 1 if args.smoke_test else config["train"].get("epochs", 10)
    output_dir = Path(config["train"].get("save_path", "results/vqvae_vil_denoise"))
    if not args.smoke_test:
        output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_metrics = run_train_epoch(
            model, teacher, train_loader, optimizer, device, config, max_batches=max_batches
        )
        val_metrics = validate(
            model, teacher, val_loader, device, config, max_batches=max_batches
        )
        row = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        print(json.dumps(row, ensure_ascii=False, indent=2))

        if not args.smoke_test:
            append_csv(output_dir / "metrics.csv", row)
            torch.save(model.state_dict(), output_dir / f"model_epoch_{epoch}.pt")

    if args.smoke_test:
        print("Smoke test passed; no checkpoint was saved.")
    else:
        print(f"Finished. Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
