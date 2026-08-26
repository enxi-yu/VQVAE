"""Run +/-10% and +/-20% structural Patch tests for Patch-sensitive v2 only.

Baseline and denoise results already exist in results/three_model_structural_patch.
"""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = [
    (
        "patch_sensitive_v2",
        ROOT / "results" / "vqvae_patch_sensitive_v2" / "model_epoch_1.pt",
    ),
]
PERCENTS = (10, 20)
OUTPUT_DIR = ROOT / "results" / "three_model_structural_patch"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, checkpoint in EXPERIMENTS:
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        for percent in PERCENTS:
            output = OUTPUT_DIR / f"{name}_patch_pm{percent}.txt"
            if output.exists() and "实验完成" in output.read_text(
                encoding="utf-8", errors="ignore"
            )[-100:]:
                print(f"Skipping completed: {output.name}", flush=True)
                continue
            print(f"Running {name}: Patch +/-{percent}%", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "view_patch_sensitivity.py"),
                    "--checkpoint",
                    str(checkpoint),
                    "--percent",
                    str(percent),
                    "--output",
                    str(output),
                ],
                check=True,
            )
    print(f"All tests completed: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
