"""Measure VQ-VAE atom sensitivity to relative pixel changes in local patches."""

import argparse
from pathlib import Path
import re

import h5py
import numpy as np
import torch

from models import VQVAE


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "vil_val.h5"
CHECKPOINT_PATH = PROJECT_DIR / "model300 (1).pt"

# 1.0 means that every pixel in the selected patch changes by 1% of itself.
PATCH_CHANGE_PERCENT = 2.0
PATCH_DIRECTIONS = (1, -1)
PATCH_SIZES = (8, 16, 32)
OUTPUT_PATH = (
    PROJECT_DIR
    / "robustness"
    / f"patch_sensitivity_plus_minus_{PATCH_CHANGE_PERCENT:g}_percent.txt"
)

LATENT_STRIDE = 8
BATCH_SIZE = 32
SAMPLE_START = 0
SAMPLE_END = None


def create_model(device):
    model = VQVAE(
        in_channels=1,
        hid_channels_1=128,
        hid_channels_2=512,
        out_channels=256,
        down_samples=3,
        num_groups=16,
        num_atoms=512,
        num_dims=256,
        beta=0.25,
    ).to(device)
    try:
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def encode_images(model, images, device):
    tensors = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1).to(device)
    with torch.no_grad():
        return model.encode_to_indices(tensors).cpu().numpy()


def find_brightest_aligned_patches(images, patch_size):
    """Return the top-left coordinates of the brightest non-overlapping patch."""
    batch, height, width = images.shape
    if height % patch_size or width % patch_size:
        raise ValueError(f"Patch size {patch_size} must divide image size {height}x{width}")

    patch_rows = height // patch_size
    patch_cols = width // patch_size
    patch_means = images.reshape(
        batch, patch_rows, patch_size, patch_cols, patch_size
    ).mean(axis=(2, 4))
    flat_indices = patch_means.reshape(batch, -1).argmax(axis=1)
    rows = (flat_indices // patch_cols) * patch_size
    cols = (flat_indices % patch_cols) * patch_size
    return rows, cols


def change_patches(images, rows, cols, patch_size, percent_change):
    """Scale every pixel in one selected patch by the same relative percentage."""
    changed = images.astype(np.float32).copy()
    factor = 1.0 + percent_change / 100.0
    for index, (row, col) in enumerate(zip(rows, cols)):
        changed[index, row : row + patch_size, col : col + patch_size] *= factor
    return np.clip(changed, 0.0, 255.0)


def patch_atom_statistics(original_atoms, changed_atoms, rows, cols, patch_size):
    """Count changed atoms inside and outside the patch-aligned latent area."""
    changed_mask = changed_atoms != original_atoms
    batch = len(changed_mask)
    local_changed = np.zeros(batch, dtype=np.int32)
    outside_changed = np.zeros(batch, dtype=np.int32)
    latent_patch_size = patch_size // LATENT_STRIDE
    local_atom_count = latent_patch_size * latent_patch_size

    for index, (row, col) in enumerate(zip(rows, cols)):
        latent_row = row // LATENT_STRIDE
        latent_col = col // LATENT_STRIDE
        local_mask = np.zeros(changed_mask.shape[1:], dtype=bool)
        local_mask[
            latent_row : latent_row + latent_patch_size,
            latent_col : latent_col + latent_patch_size,
        ] = True
        local_changed[index] = int(changed_mask[index][local_mask].sum())
        outside_changed[index] = int(changed_mask[index][~local_mask].sum())

    return local_changed, outside_changed, local_atom_count


PATCH_RESULT_PATTERN = re.compile(
    r"^sample (?P<sample>\d+), IN frame (?P<frame>\d+), "
    r"patch (?P<size>\d+)x\d+ at .* relative change "
    r"(?P<percent>[+-]?\d+(?:\.\d+)?)%: pixel MAE "
    r"(?P<mae>\d+(?:\.\d+)?)/255; atom changed (?P<total>\d+)/256; "
    r"atom unchanged .*; local changed (?P<local>\d+)/(?P<local_count>\d+) "
    r".*; outside changed (?P<outside>\d+)$"
)


def create_empty_totals():
    return {
        (size, direction): {
            "images": 0,
            "pixel_mae_sum": 0.0,
            "total_atom_changes": 0,
            "local_atom_changes": 0,
            "outside_atom_changes": 0,
            "local_atom_count": (size // LATENT_STRIDE) ** 2,
        }
        for size in PATCH_SIZES
        for direction in PATCH_DIRECTIONS
    }


def load_existing_progress(path, totals):
    """Read completed records and rebuild totals from an interrupted report."""
    completed = set()
    has_summary = False
    if not path.exists():
        return completed, has_summary

    with path.open("r", encoding="utf-8", errors="ignore") as report:
        for raw_line in report:
            line = raw_line.strip()
            if line == "实验完成":
                has_summary = True
            match = PATCH_RESULT_PATTERN.match(line)
            if not match:
                continue

            percent = float(match.group("percent"))
            if not np.isclose(abs(percent), PATCH_CHANGE_PERCENT):
                continue
            patch_size = int(match.group("size"))
            direction = 1 if percent > 0 else -1
            key = (
                int(match.group("frame")) - 1,
                int(match.group("sample")),
                patch_size,
                direction,
            )
            if key in completed or (patch_size, direction) not in totals:
                continue

            completed.add(key)
            values = totals[(patch_size, direction)]
            values["images"] += 1
            values["pixel_mae_sum"] += float(match.group("mae"))
            values["total_atom_changes"] += int(match.group("total"))
            values["local_atom_changes"] += int(match.group("local"))
            values["outside_atom_changes"] += int(match.group("outside"))

    return completed, has_summary


def ensure_trailing_newline(path):
    """Prevent a resumed line from joining a partially written final line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as report:
        report.seek(-1, 2)
        if report.read(1) != b"\n":
            report.write(b"\n")


def main():
    global CHECKPOINT_PATH, OUTPUT_PATH, PATCH_CHANGE_PERCENT
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--percent", type=float, default=PATCH_CHANGE_PERCENT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    CHECKPOINT_PATH = args.checkpoint
    PATCH_CHANGE_PERCENT = args.percent
    OUTPUT_PATH = args.output or (
        PROJECT_DIR
        / "robustness"
        / f"patch_sensitivity_plus_minus_{PATCH_CHANGE_PERCENT:g}_percent.txt"
    )

    if PATCH_CHANGE_PERCENT <= 0:
        raise ValueError("PATCH_CHANGE_PERCENT must be greater than 0")
    if any(direction not in (-1, 1) for direction in PATCH_DIRECTIONS):
        raise ValueError("PATCH_DIRECTIONS can contain only 1 and -1")
    if any(size < LATENT_STRIDE or size % LATENT_STRIDE for size in PATCH_SIZES):
        raise ValueError("Every patch size must be a multiple of LATENT_STRIDE")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"H5 dataset not found: {DATA_PATH}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model weight not found: {CHECKPOINT_PATH}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    totals = create_empty_totals()
    completed, has_summary = load_existing_progress(OUTPUT_PATH, totals)
    if has_summary:
        print("The patch-sensitivity test is already complete.")
        print(f"Results: {OUTPUT_PATH}")
        return
    if completed:
        print(f"Resuming from {len(completed)} completed records.")
    ensure_trailing_newline(OUTPUT_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(device)
    is_new_report = not OUTPUT_PATH.exists() or OUTPUT_PATH.stat().st_size == 0

    with h5py.File(DATA_PATH, "r") as dataset, OUTPUT_PATH.open(
        "a", encoding="utf-8"
    ) as report:
        source = dataset["IN"]
        total_samples, _, _, frame_count = source.shape
        end = total_samples if SAMPLE_END is None else min(SAMPLE_END, total_samples)
        if not 0 <= SAMPLE_START < end:
            raise ValueError(f"Invalid sample range: {SAMPLE_START} to {end}")

        if is_new_report:
            report.write(
                "VQ-VAE 局部 Patch 相对像素变化敏感度实验\n"
                "=======================================\n\n"
                f"数据集：{DATA_PATH}\n"
                f"样本范围：{SAMPLE_START} 至 {end - 1}\n"
                f"帧范围：IN frame 1 至 IN frame {frame_count}\n"
                f"Patch 尺寸：{PATCH_SIZES}\n"
                f"Patch 变化：分别乘以 {1 + PATCH_CHANGE_PERCENT / 100:.4f} 和 "
                f"{1 - PATCH_CHANGE_PERCENT / 100:.4f}，即相对 "
                f"±{PATCH_CHANGE_PERCENT:g}%\n"
                "像素保留浮点数，变化后限制在 0 至 255 范围内。\n"
                "Patch 位置：每张图中平均像素值最高的对齐区域。\n"
                f"输入到 atom 的空间缩放比例：{LATENT_STRIDE}:1。\n\n"
            )

        for frame_index in range(frame_count):
            for start in range(SAMPLE_START, end, BATCH_SIZE):
                batch_end = min(start + BATCH_SIZE, end)
                batch_samples = range(start, batch_end)
                if all(
                    (frame_index, sample, size, direction) in completed
                    for sample in batch_samples
                    for size in PATCH_SIZES
                    for direction in PATCH_DIRECTIONS
                ):
                    print(
                        f"Skipped completed IN frame {frame_index + 1}/{frame_count}, "
                        f"samples {start}-{batch_end - 1}/{end - 1}",
                        flush=True,
                    )
                    continue

                originals = np.asarray(
                    source[start:batch_end, :, :, frame_index], dtype=np.uint8
                )
                original_atoms = encode_images(model, originals, device)

                for patch_size in PATCH_SIZES:
                    rows, cols = find_brightest_aligned_patches(originals, patch_size)

                    for direction in PATCH_DIRECTIONS:
                        missing_offsets = [
                            offset
                            for offset, sample_index in enumerate(range(start, batch_end))
                            if (
                                frame_index,
                                sample_index,
                                patch_size,
                                direction,
                            )
                            not in completed
                        ]
                        if not missing_offsets:
                            continue

                        signed_percent = direction * PATCH_CHANGE_PERCENT
                        changed_images = change_patches(
                            originals, rows, cols, patch_size, signed_percent
                        )
                        changed_atoms = encode_images(model, changed_images, device)
                        pixel_maes = np.abs(
                            changed_images - originals.astype(np.float32)
                        ).mean(axis=(1, 2))
                        total_changes = (changed_atoms != original_atoms).sum(axis=(1, 2))
                        local_changes, outside_changes, local_atom_count = (
                            patch_atom_statistics(
                                original_atoms,
                                changed_atoms,
                                rows,
                                cols,
                                patch_size,
                            )
                        )

                        values = totals[(patch_size, direction)]
                        values["images"] += len(missing_offsets)
                        values["pixel_mae_sum"] += float(
                            pixel_maes[missing_offsets].sum()
                        )
                        values["total_atom_changes"] += int(
                            total_changes[missing_offsets].sum()
                        )
                        values["local_atom_changes"] += int(
                            local_changes[missing_offsets].sum()
                        )
                        values["outside_atom_changes"] += int(
                            outside_changes[missing_offsets].sum()
                        )

                        lines = []
                        for offset in missing_offsets:
                            sample_index = start + offset
                            local_rate = local_changes[offset] / local_atom_count * 100
                            total_unchanged = (1 - total_changes[offset] / 256) * 100
                            lines.append(
                                f"sample {sample_index}, IN frame {frame_index + 1}, "
                                f"patch {patch_size}x{patch_size} at "
                                f"({rows[offset]}, {cols[offset]}), "
                                f"relative change {signed_percent:+g}%: "
                                f"pixel MAE {pixel_maes[offset]:.6f}/255; "
                                f"atom changed {int(total_changes[offset])}/256; "
                                f"atom unchanged {total_unchanged:.2f}%; "
                                f"local changed {int(local_changes[offset])}/{local_atom_count} "
                                f"({local_rate:.2f}%); "
                                f"outside changed {int(outside_changes[offset])}"
                            )
                            completed.add(
                                (frame_index, sample_index, patch_size, direction)
                            )
                        report.write("\n".join(lines) + "\n")
                        report.flush()

                print(
                    f"Finished IN frame {frame_index + 1}/{frame_count}, "
                    f"samples {start}-{batch_end - 1}/{end - 1}",
                    flush=True,
                )

        report.write("\n汇总\n----\n")
        for patch_size in PATCH_SIZES:
            for direction in PATCH_DIRECTIONS:
                values = totals[(patch_size, direction)]
                image_count = values["images"]
                local_positions = image_count * values["local_atom_count"]
                mean_pixel_mae = values["pixel_mae_sum"] / image_count
                mean_total_changes = values["total_atom_changes"] / image_count
                mean_local_changes = values["local_atom_changes"] / image_count
                local_change_rate = (
                    values["local_atom_changes"] / local_positions * 100
                )
                mean_outside_changes = values["outside_atom_changes"] / image_count
                signed_percent = direction * PATCH_CHANGE_PERCENT
                report.write(
                    f"Patch {patch_size}x{patch_size}，相对变化 {signed_percent:+g}%："
                    f"图像数 {image_count}；"
                    f"平均 pixel MAE {mean_pixel_mae:.6f}/255；"
                    f"平均 atom 改变 {mean_total_changes:.4f}/256；"
                    f"Patch 对应区域平均改变 {mean_local_changes:.4f}/"
                    f"{values['local_atom_count']}（{local_change_rate:.2f}%）；"
                    f"Patch 外平均改变 {mean_outside_changes:.4f}\n"
                )
        report.write("实验完成\n")

    print("Finished the patch-sensitivity test.")
    print(f"Saved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
