"""Generate representative image comparisons for the experiment report."""

from pathlib import Path
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "vil_val.h5"
OUTPUT_DIR = PROJECT_DIR / "robustness" / "report_examples"
RANDOM_SEED = 42
BATCH_SIZE = 32
CASE_SAMPLES = (3, 4, 15, 29, 31)

VIL_COLORS = np.array(
    [
        [0, 0, 0],
        [0.30196078431372547, 0.30196078431372547, 0.30196078431372547],
        [0.1568627450980392, 0.7450980392156863, 0.1568627450980392],
        [0.09803921568627451, 0.5882352941176471, 0.09803921568627451],
        [0.0392156862745098, 0.4117647058823529, 0.0392156862745098],
        [0.0392156862745098, 0.29411764705882354, 0.0392156862745098],
        [0.9607843137254902, 0.9607843137254902, 0.0],
        [0.9294117647058824, 0.6745098039215687, 0.0],
        [0.9411764705882353, 0.43137254901960786, 0.0],
        [0.6274509803921569, 0.0, 0.0],
        [0.9058823529411765, 0.0, 1.0],
    ],
    dtype=np.float32,
)
VIL_LEVELS = np.array(
    [0.0, 16.0, 31.0, 59.0, 74.0, 100.0, 133.0, 160.0, 181.0, 219.0, 255.0],
    dtype=np.float32,
)
VIL_CMAP = ListedColormap(VIL_COLORS)
VIL_NORM = BoundaryNorm(VIL_LEVELS, VIL_CMAP.N, clip=True)


def random_pixel_change(images, magnitude, ratio, rng):
    selected = rng.random(images.shape) < ratio
    signs = rng.integers(0, 2, size=images.shape, dtype=np.int8)
    changes = np.where(signs == 0, -magnitude, magnitude)
    return np.clip(images.astype(np.int16) + np.where(selected, changes, 0), 0, 255).astype(np.uint8)


def gaussian_noise(images, sigma, rng):
    noise = rng.normal(0.0, sigma, size=images.shape).astype(np.float32)
    return np.clip(images.astype(np.float32) + noise, 0.0, 255.0)


def read_case_metrics(result_file, descriptor):
    """Read the original experiment metrics for the selected case samples."""
    metrics_by_sample = {}
    pattern = re.compile(
        r"sample (\d+), IN frame 1, .*: pixel MAE ([0-9.]+)/255; "
        r"atom changed (\d+)/256; unchanged ([0-9.]+)%"
    )
    for line in (PROJECT_DIR / "robustness" / result_file).read_text(encoding="utf-8").splitlines():
        if descriptor not in line:
            continue
        match = pattern.fullmatch(line)
        if match and int(match.group(1)) in CASE_SAMPLES:
            sample = int(match.group(1))
            metrics_by_sample[sample] = {
                "sample": sample,
                "mae": match.group(2),
                "changed": int(match.group(3)),
                "unchanged": match.group(4),
            }
    if set(metrics_by_sample) != set(CASE_SAMPLES):
        raise ValueError(f"Could not read all case metrics from {result_file}: {descriptor}")
    return [metrics_by_sample[sample] for sample in CASE_SAMPLES]


def save_cases(originals, changed, cases, title, output_name):
    figure, axes = plt.subplots(len(cases), 2, figsize=(6, 3 * len(cases)), squeeze=False)
    figure.suptitle(title, fontsize=10)

    for row, case in enumerate(cases):
        sample = case["sample"]
        original = originals[sample]
        modified = changed[sample]
        axes[row, 0].imshow(original, cmap=VIL_CMAP, norm=VIL_NORM)
        metrics = (
            f"MAE {case['mae']}/255\n"
            f"atom changed {case['changed']}/256, unchanged {case['unchanged']}%"
        )
        axes[row, 0].set_title(f"Sample {sample}: original", fontsize=8)
        axes[row, 1].imshow(modified, cmap=VIL_CMAP, norm=VIL_NORM)
        axes[row, 1].set_title(f"Changed image\n{metrics}", fontsize=7)

        for axis in axes[row]:
            axis.axis("off")

    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output_path = OUTPUT_DIR / output_name
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATA_PATH, "r") as dataset:
        originals = np.asarray(dataset["IN"][:BATCH_SIZE, :, :, 0], dtype=np.uint8)

    case_specs = [
        ("random_1pct_pm1", random_pixel_change(originals, 1, 0.01, np.random.default_rng(RANDOM_SEED)), "1% pixels: random +1 or -1", "pixelwise_random_plus_minus_1_1_percent.txt", "random ±1"),
        ("random_5pct_pm1", random_pixel_change(originals, 1, 0.05, np.random.default_rng(RANDOM_SEED)), "5% pixels: random +1 or -1", "pixelwise_random_plus_minus_1_5_percent.txt", "random ±1"),
        ("random_1pct_pm2", random_pixel_change(originals, 2, 0.01, np.random.default_rng(RANDOM_SEED)), "1% pixels: random +2 or -2", "pixelwise_random_plus_minus_2_1_percent.txt", "random ±2"),
        ("random_5pct_pm2", random_pixel_change(originals, 2, 0.05, np.random.default_rng(RANDOM_SEED)), "5% pixels: random +2 or -2", "pixelwise_random_plus_minus_2_5_percent.txt", "random ±2"),
        ("random_100pct_pm1", random_pixel_change(originals, 1, 1.0, np.random.default_rng(RANDOM_SEED)), "100% pixels: random +1 or -1", "pixelwise_random_plus_minus_1.txt", "random ±1"),
        ("random_100pct_pm2", random_pixel_change(originals, 2, 1.0, np.random.default_rng(RANDOM_SEED)), "100% pixels: random +2 or -2", "pixelwise_random_plus_minus_2.txt", "random ±2"),
        ("brightness_plus_1", np.clip(originals.astype(np.int16) + 1, 0, 255).astype(np.uint8), "Uniform brightness +1", "brightness_plus_minus_1.txt", "brightness +1"),
        ("brightness_minus_1", np.clip(originals.astype(np.int16) - 1, 0, 255).astype(np.uint8), "Uniform brightness -1", "brightness_plus_minus_1.txt", "brightness -1"),
        ("gaussian_sigma_0_5", gaussian_noise(originals, 0.5, np.random.default_rng(RANDOM_SEED)), "Gaussian noise: sigma=0.5", "gaussian_noise_sigma_0.5.txt", "Gaussian sigma 0.5"),
        ("gaussian_sigma_1", gaussian_noise(originals, 1.0, np.random.default_rng(RANDOM_SEED)), "Gaussian noise: sigma=1", "gaussian_noise_sigma_1.txt", "Gaussian sigma 1"),
        ("gaussian_sigma_2", gaussian_noise(originals, 2.0, np.random.default_rng(RANDOM_SEED)), "Gaussian noise: sigma=2", "gaussian_noise_sigma_2.txt", "Gaussian sigma 2"),
    ]

    for output_stem, changed, title, result_file, descriptor in case_specs:
        save_cases(
            originals,
            changed,
            read_case_metrics(result_file, descriptor),
            title,
            f"{output_stem}.png",
        )


if __name__ == "__main__":
    main()
