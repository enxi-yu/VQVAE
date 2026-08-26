"""View selected frames from an H5 image dataset."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="View real images stored in an H5 dataset.")
    parser.add_argument("--data", type=Path, default=Path("data/vil_val.h5"))
    parser.add_argument("--source", choices=("IN", "OUT"), default="IN")
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        default=[15, 3],
        help="Sample numbers, for example: --samples 15 3",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=[1],
        help="Frame numbers starting from 1, for example: --frames 9 10",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional output image path. The window is still displayed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(args.data.resolve())

    with h5py.File(args.data, "r") as dataset:
        if args.source not in dataset:
            raise KeyError(f"Dataset does not contain {args.source!r}")

        source = dataset[args.source]
        sample_count, _, _, frame_count = source.shape
        if any(sample < 0 or sample >= sample_count for sample in args.samples):
            raise IndexError(f"Sample must be between 0 and {sample_count - 1}")
        if any(frame < 1 or frame > frame_count for frame in args.frames):
            raise IndexError(f"Frame must be between 1 and {frame_count}")

        # Report frame numbers start at 1; H5 array indices start at 0.
        selections = [
            (sample, frame, source[sample, :, :, frame - 1])
            for sample in args.samples
            for frame in args.frames
        ]

    figure, axes = plt.subplots(
        1, len(selections), figsize=(4 * len(selections), 4), squeeze=False
    )
    for axis, (sample, frame, image) in zip(axes[0], selections):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"Sample {sample} - {args.source} frame {frame}")
        axis.axis("off")

    figure.tight_layout()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.save, dpi=200, bbox_inches="tight")
        print(f"Saved image to: {args.save.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
