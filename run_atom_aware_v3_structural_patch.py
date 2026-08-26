"""Run structural Patch tests for Atom-aware v3 only."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "results" / "vqvae_atom_aware_v3" / "model_epoch_1.pt"
OUTPUT_DIR = ROOT / "results" / "three_model_structural_patch"


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for percent in (10, 20):
        output = OUTPUT_DIR / f"atom_aware_v3_patch_pm{percent}.txt"
        if output.exists() and "实验完成" in output.read_text(
            encoding="utf-8", errors="ignore"
        )[-100:]:
            print(f"Skipping completed: {output.name}", flush=True)
            continue
        print(f"Running Atom-aware v3: Patch +/-{percent}%", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "view_patch_sensitivity.py"),
                "--checkpoint",
                str(CHECKPOINT),
                "--percent",
                str(percent),
                "--output",
                str(output),
            ],
            check=True,
        )
    print(f"All v3 Patch tests completed: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
