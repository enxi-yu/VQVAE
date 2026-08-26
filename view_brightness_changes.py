"""Test VQ-VAE atom consistency under uniform image brightness changes."""

from pathlib import Path

import h5py
import numpy as np
import torch

from models import VQVAE


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "vil_val.h5"
CHECKPOINT_PATH = PROJECT_DIR / "model300 (1).pt"

BRIGHTNESS_CHANGE = 1
OUTPUT_PATH = (
    PROJECT_DIR
    / "robustness"
    / f"brightness_plus_minus_{BRIGHTNESS_CHANGE}.txt"
)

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


def change_brightness(images, change):
    """Apply the same integer brightness change to every pixel."""
    changed = images.astype(np.int16) + change
    return np.clip(changed, 0, 255).astype(np.uint8)


def encode_images(model, images, device):
    tensors = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1).to(device)
    with torch.no_grad():
        return model.encode_to_indices(tensors).cpu().numpy()


def main():
    if BRIGHTNESS_CHANGE <= 0:
        raise ValueError("BRIGHTNESS_CHANGE must be greater than 0")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"H5 dataset not found: {DATA_PATH}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model weight not found: {CHECKPOINT_PATH}")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Rename or delete it before starting a new run."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(device)
    changes = (BRIGHTNESS_CHANGE, -BRIGHTNESS_CHANGE)
    totals = {
        change: {"images": 0, "pixel_mae_sum": 0.0, "atom_changes": 0}
        for change in changes
    }

    with h5py.File(DATA_PATH, "r") as dataset, OUTPUT_PATH.open("x", encoding="utf-8") as report:
        source = dataset["IN"]
        total_samples, _, _, frame_count = source.shape
        end = total_samples if SAMPLE_END is None else min(SAMPLE_END, total_samples)
        if not 0 <= SAMPLE_START < end:
            raise ValueError(f"Invalid sample range: {SAMPLE_START} to {end}")

        report.write(
            "VQ-VAE 同一图像整体亮度变化实验\n"
            "================================\n\n"
            f"数据集：{DATA_PATH}\n"
            f"样本范围：{SAMPLE_START} 至 {end - 1}\n"
            f"帧范围：IN frame 1 至 IN frame {frame_count}\n"
            f"亮度变化：整张图统一 +{BRIGHTNESS_CHANGE} 和 -{BRIGHTNESS_CHANGE}\n"
            "像素值在变化后裁剪到 [0, 255]。\n\n"
        )

        for frame_index in range(frame_count):
            for start in range(SAMPLE_START, end, BATCH_SIZE):
                batch_end = min(start + BATCH_SIZE, end)
                originals = np.asarray(
                    source[start:batch_end, :, :, frame_index], dtype=np.uint8
                )
                original_atoms = encode_images(model, originals, device)
                lines = []

                for change in changes:
                    changed_images = change_brightness(originals, change)
                    changed_atoms = encode_images(model, changed_images, device)
                    pixel_maes = np.abs(
                        changed_images.astype(np.int16) - originals.astype(np.int16)
                    ).mean(axis=(1, 2))
                    atom_changes = (changed_atoms != original_atoms).sum(axis=(1, 2))

                    totals[change]["images"] += len(originals)
                    totals[change]["pixel_mae_sum"] += float(pixel_maes.sum())
                    totals[change]["atom_changes"] += int(atom_changes.sum())

                    direction = f"+{change}" if change > 0 else str(change)
                    for offset, sample_index in enumerate(range(start, batch_end)):
                        atom_changed = int(atom_changes[offset])
                        unchanged_rate = (1 - atom_changed / 256) * 100
                        lines.append(
                            f"sample {sample_index}, IN frame {frame_index + 1}, "
                            f"brightness {direction}: pixel MAE {pixel_maes[offset]:.6f}/255; "
                            f"atom changed {atom_changed}/256; "
                            f"unchanged {unchanged_rate:.2f}%"
                        )

                report.write("\n".join(lines) + "\n")
                report.flush()
                print(
                    f"Finished IN frame {frame_index + 1}/{frame_count}, "
                    f"samples {start}-{batch_end - 1}/{end - 1}",
                    flush=True,
                )

        report.write("\n汇总\n----\n")
        for change in changes:
            values = totals[change]
            image_count = values["images"]
            mean_pixel_mae = values["pixel_mae_sum"] / image_count
            mean_atom_changes = values["atom_changes"] / image_count
            mean_unchanged_rate = (1 - mean_atom_changes / 256) * 100
            direction = f"+{change}" if change > 0 else str(change)
            report.write(
                f"整图亮度 {direction}：图像数 {image_count}；"
                f"平均 pixel MAE {mean_pixel_mae:.6f}/255；"
                f"平均 atom 改变 {mean_atom_changes:.4f}/256；"
                f"平均 atom 一致率 {mean_unchanged_rate:.2f}%\n"
            )

    print("Finished all brightness-change tests.")
    print(f"Saved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
