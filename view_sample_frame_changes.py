"""Test VQ-VAE atom consistency under tiny pixel-wise perturbations."""

from pathlib import Path
import re

import h5py
import numpy as np
import torch

from models import VQVAE


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "vil_val.h5"
CHECKPOINT_PATH = PROJECT_DIR / "model300 (1).pt"
PIXEL_CHANGE_RATIO = 1
RELATIVE_CHANGE_PERCENT = 2.0
PIXEL_CHANGE_PERCENT = PIXEL_CHANGE_RATIO * 100
OUTPUT_PATH = (
    PROJECT_DIR
    / "robustness"
    / (
        f"pixelwise_random_relative_plus_minus_{RELATIVE_CHANGE_PERCENT:g}_percent_"
        f"{PIXEL_CHANGE_PERCENT:g}_percent_pixels.txt"
    )
)
BATCH_SIZE = 32
RANDOM_SEED = 42

# None means process all samples. Set an end number only for a small test.
SAMPLE_START = 0
SAMPLE_END = None


def create_model(device):
    model = VQVAE(
        in_channels=1, hid_channels_1=128, hid_channels_2=512,
        out_channels=256, down_samples=3, num_groups=16,
        num_atoms=512, num_dims=256, beta=0.25,
    ).to(device)
    try:
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def add_random_relative_plus_minus(images, percent, ratio, rng):
    """Select pixels randomly and scale each one by its own random +/- percent."""
    if percent <= 0:
        raise ValueError("percent must be greater than 0")
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be greater than 0 and at most 1")

    selected = rng.random(images.shape) < ratio
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=images.shape)
    factors = 1.0 + signs * percent / 100.0
    originals = images.astype(np.float32)
    perturbed = np.where(selected, originals * factors, originals)
    return np.clip(perturbed, 0.0, 255.0), selected


def encode_images(model, images, device):
    tensors = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1).to(device)
    with torch.no_grad():
        return model.encode_to_indices(tensors).cpu().numpy()


PIXEL_RESULT_PATTERN = re.compile(
    r"^sample (?P<sample>\d+), IN frame (?P<frame>\d+), "
    r"random relative (?:±|[+-])?\d+(?:\.\d+)?%: selected pixels "
    r"(?P<selected>\d+)/\d+ .*; pixel MAE (?P<mae>\d+(?:\.\d+)?)/255; "
    r"atom changed (?P<atoms>\d+)/256; unchanged .*$"
)


def create_empty_totals():
    return {
        "images": 0,
        "selected_pixels": 0,
        "pixel_mae_sum": 0.0,
        "atom_changes": 0,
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
            match = PIXEL_RESULT_PATTERN.match(line)
            if not match:
                continue
            key = (int(match.group("frame")) - 1, int(match.group("sample")))
            if key in completed:
                continue
            completed.add(key)
            totals["images"] += 1
            totals["selected_pixels"] += int(match.group("selected"))
            totals["pixel_mae_sum"] += float(match.group("mae"))
            totals["atom_changes"] += int(match.group("atoms"))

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
    if RELATIVE_CHANGE_PERCENT <= 0:
        raise ValueError("RELATIVE_CHANGE_PERCENT must be greater than 0")
    if not 0 < PIXEL_CHANGE_RATIO <= 1:
        raise ValueError("PIXEL_CHANGE_RATIO must be greater than 0 and at most 1")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"H5 dataset not found: {DATA_PATH}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model weight not found: {CHECKPOINT_PATH}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    totals = create_empty_totals()
    completed, has_summary = load_existing_progress(OUTPUT_PATH, totals)
    if has_summary:
        print("The pixel-wise perturbation test is already complete.")
        print(f"Results: {OUTPUT_PATH}")
        return
    if completed:
        print(f"Resuming from {len(completed)} completed records.")
    ensure_trailing_newline(OUTPUT_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(device)
    rng = np.random.default_rng(RANDOM_SEED)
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
                "VQ-VAE 随机像素相对变化实验\n"
                "==============================\n\n"
                f"数据集：{DATA_PATH}\n"
                f"样本范围：{SAMPLE_START} 至 {end - 1}\n"
                f"帧范围：IN frame 1 至 IN frame {frame_count}\n"
                f"随机种子：{RANDOM_SEED}\n"
                f"每张图随机选择约 {PIXEL_CHANGE_PERCENT:g}% 的像素。\n"
                f"每个选中像素独立、等概率地增加或减少自身数值的 "
                f"{RELATIVE_CHANGE_PERCENT:g}%。\n"
                "像素保留浮点数，变化后限制在 0 至 255 范围内。\n\n"
            )

        for frame_index in range(frame_count):
            for start in range(SAMPLE_START, end, BATCH_SIZE):
                batch_end = min(start + BATCH_SIZE, end)
                originals = np.asarray(source[start:batch_end, :, :, frame_index], dtype=np.uint8)
                perturbed, selected = add_random_relative_plus_minus(
                    originals,
                    RELATIVE_CHANGE_PERCENT,
                    PIXEL_CHANGE_RATIO,
                    rng,
                )
                missing_offsets = [
                    offset
                    for offset, sample_index in enumerate(range(start, batch_end))
                    if (frame_index, sample_index) not in completed
                ]
                if not missing_offsets:
                    print(
                        f"Skipped completed IN frame {frame_index + 1}/{frame_count}, "
                        f"samples {start}-{batch_end - 1}/{end - 1}",
                        flush=True,
                    )
                    continue

                original_subset = originals[missing_offsets]
                perturbed_subset = perturbed[missing_offsets]
                selected_subset = selected[missing_offsets]
                original_atoms = encode_images(model, original_subset, device)
                perturbed_atoms = encode_images(model, perturbed_subset, device)
                pixel_maes = np.abs(
                    perturbed_subset - original_subset.astype(np.float32)
                ).mean(axis=(1, 2))
                selected_counts = selected_subset.sum(axis=(1, 2))
                atom_changes = (perturbed_atoms != original_atoms).sum(axis=(1, 2))

                totals["images"] += len(missing_offsets)
                totals["selected_pixels"] += int(selected_counts.sum())
                totals["pixel_mae_sum"] += float(pixel_maes.sum())
                totals["atom_changes"] += int(atom_changes.sum())

                lines = []
                for result_offset, original_offset in enumerate(missing_offsets):
                    sample_index = start + original_offset
                    changed = int(atom_changes[result_offset])
                    unchanged_rate = (1 - changed / 256) * 100
                    image_pixels = original_subset[result_offset].size
                    actual_ratio = selected_counts[result_offset] / image_pixels * 100
                    lines.append(
                        f"sample {sample_index}, IN frame {frame_index + 1}, "
                        f"random relative ±{RELATIVE_CHANGE_PERCENT:g}%: "
                        f"selected pixels {int(selected_counts[result_offset])}/"
                        f"{image_pixels} ({actual_ratio:.2f}%); "
                        f"pixel MAE {pixel_maes[result_offset]:.6f}/255; "
                        f"atom changed {changed}/256; unchanged {unchanged_rate:.2f}%"
                    )
                    completed.add((frame_index, sample_index))

                report.write("\n".join(lines) + "\n")
                report.flush()
                print(
                    f"Finished IN frame {frame_index + 1}/{frame_count}, "
                    f"samples {start}-{batch_end - 1}/{end - 1}",
                    flush=True,
                )

        report.write("\n汇总\n----\n")
        values = totals
        image_count = values["images"]
        total_image_pixels = image_count * source.shape[1] * source.shape[2]
        mean_selected_ratio = totals["selected_pixels"] / total_image_pixels * 100
        mean_pixel_mae = values["pixel_mae_sum"] / image_count
        mean_atom_changes = values["atom_changes"] / image_count
        mean_unchanged_rate = (1 - mean_atom_changes / 256) * 100
        report.write(
            f"随机相对 ±{RELATIVE_CHANGE_PERCENT:g}%：图像数 {image_count}；"
            f"平均选中像素比例 {mean_selected_ratio:.4f}%；"
            f"平均 pixel MAE {mean_pixel_mae:.6f}/255；"
            f"平均 atom 改变 {mean_atom_changes:.4f}/256；"
            f"平均 atom 一致率 {mean_unchanged_rate:.2f}%\n"
        )
        report.write("实验完成\n")

    print("Finished all pixel-wise perturbation tests.")
    print(f"Saved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
