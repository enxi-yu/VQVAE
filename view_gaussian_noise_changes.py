"""Test VQ-VAE atom consistency under Gaussian pixel noise."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from models import VQVAE


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "vil_val.h5"
CHECKPOINT_PATH = PROJECT_DIR / "model300 (1).pt"

# Standard deviation of Gaussian noise in the original 0-255 pixel scale.
GAUSSIAN_SIGMA = 2.0
OUTPUT_PATH = (
    PROJECT_DIR
    / "robustness"
    / f"gaussian_noise_sigma_{GAUSSIAN_SIGMA:g}.txt"
)

BATCH_SIZE = 32
RANDOM_SEED = 42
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


def add_gaussian_noise(images, sigma, rng):
    """Add independent zero-mean Gaussian noise to every pixel."""
    noise = rng.normal(0.0, sigma, size=images.shape).astype(np.float32)
    noisy_images = images.astype(np.float32) + noise
    return np.clip(noisy_images, 0.0, 255.0)


def encode_images(model, images, device):
    tensors = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1).to(device)
    with torch.no_grad():
        return model.encode_to_indices(tensors).cpu().numpy()


def main():
    global CHECKPOINT_PATH, OUTPUT_PATH, GAUSSIAN_SIGMA
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--sigma", type=float, default=GAUSSIAN_SIGMA)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    CHECKPOINT_PATH = args.checkpoint
    GAUSSIAN_SIGMA = args.sigma
    OUTPUT_PATH = args.output or (
        PROJECT_DIR / "robustness" / f"gaussian_noise_sigma_{GAUSSIAN_SIGMA:g}.txt"
    )

    if GAUSSIAN_SIGMA <= 0:
        raise ValueError("GAUSSIAN_SIGMA must be greater than 0")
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
    rng = np.random.default_rng(RANDOM_SEED)

    image_count = 0
    pixel_mae_sum = 0.0
    atom_changes_total = 0

    with h5py.File(DATA_PATH, "r") as dataset, OUTPUT_PATH.open("x", encoding="utf-8") as report:
        source = dataset["IN"]
        total_samples, _, _, frame_count = source.shape
        end = total_samples if SAMPLE_END is None else min(SAMPLE_END, total_samples)
        if not 0 <= SAMPLE_START < end:
            raise ValueError(f"Invalid sample range: {SAMPLE_START} to {end}")

        report.write(
            "VQ-VAE 同一图像高斯噪声实验\n"
            "============================\n\n"
            f"数据集：{DATA_PATH}\n"
            f"样本范围：{SAMPLE_START} 至 {end - 1}\n"
            f"帧范围：IN frame 1 至 IN frame {frame_count}\n"
            f"高斯噪声：均值 0，标准差 sigma={GAUSSIAN_SIGMA:g}\n"
            f"随机种子：{RANDOM_SEED}\n"
            "噪声单位使用原始 [0, 255] 像素尺度，变化后裁剪到 [0, 255]。\n\n"
        )

        for frame_index in range(frame_count):
            for start in range(SAMPLE_START, end, BATCH_SIZE):
                batch_end = min(start + BATCH_SIZE, end)
                originals = np.asarray(
                    source[start:batch_end, :, :, frame_index], dtype=np.uint8
                )
                noisy_images = add_gaussian_noise(originals, GAUSSIAN_SIGMA, rng)

                original_atoms = encode_images(model, originals, device)
                noisy_atoms = encode_images(model, noisy_images, device)

                pixel_maes = np.abs(
                    noisy_images - originals.astype(np.float32)
                ).mean(axis=(1, 2))
                atom_changes = (noisy_atoms != original_atoms).sum(axis=(1, 2))

                image_count += len(originals)
                pixel_mae_sum += float(pixel_maes.sum())
                atom_changes_total += int(atom_changes.sum())

                lines = []
                for offset, sample_index in enumerate(range(start, batch_end)):
                    atom_changed = int(atom_changes[offset])
                    unchanged_rate = (1 - atom_changed / 256) * 100
                    lines.append(
                        f"sample {sample_index}, IN frame {frame_index + 1}, "
                        f"Gaussian sigma {GAUSSIAN_SIGMA:g}: "
                        f"pixel MAE {pixel_maes[offset]:.6f}/255; "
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

        mean_pixel_mae = pixel_mae_sum / image_count
        mean_atom_changes = atom_changes_total / image_count
        mean_unchanged_rate = (1 - mean_atom_changes / 256) * 100
        report.write(
            "\n汇总\n----\n"
            f"Gaussian sigma {GAUSSIAN_SIGMA:g}：图像数 {image_count}；"
            f"平均 pixel MAE {mean_pixel_mae:.6f}/255；"
            f"平均 atom 改变 {mean_atom_changes:.4f}/256；"
            f"平均 atom 一致率 {mean_unchanged_rate:.2f}%\n"
        )

    print("Finished the Gaussian-noise test.")
    print(f"Saved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
