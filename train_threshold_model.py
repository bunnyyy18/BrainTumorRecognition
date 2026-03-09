from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class TrainConfig:
    input_path: Path
    output_dir: Path
    max_samples: int = 2_000_000
    seed: int = 42


def iter_nifti_files(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    return sorted([*p.glob("*.nii"), *p.glob("*.nii.gz")])


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x.astype(np.float32, copy=False)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def load_nifti_volume(path: Path) -> np.ndarray:
    import nibabel as nib

    vol = nib.load(str(path)).get_fdata()
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {vol.shape} for {path}")
    return vol


def sample_foreground_values(vol01: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Sample values likely belonging to anatomy (exclude background).
    We use a simple cutoff after normalization; this is just to learn stable
    percentiles across the dataset.
    """
    vals = vol01[vol01 > 0.02]
    if vals.size == 0:
        return vals
    # Randomly shuffle and sub-sample to keep memory bounded per volume.
    take = min(vals.size, 500_000)
    idx = rng.choice(vals.size, size=take, replace=False)
    return vals[idx]


def train_thresholds(files: list[Path], max_samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    all_vals: list[np.ndarray] = []

    for f in files:
        vol = load_nifti_volume(f)
        vol01 = normalize01(vol)
        vals = sample_foreground_values(vol01, rng)
        if vals.size:
            all_vals.append(vals.astype(np.float32, copy=False))

    if not all_vals:
        raise SystemExit("No usable foreground voxels found to train thresholds.")

    merged = np.concatenate(all_vals, axis=0)
    if merged.size > max_samples:
        idx = rng.choice(merged.size, size=max_samples, replace=False)
        merged = merged[idx]

    p50 = float(np.percentile(merged, 50))
    p80 = float(np.percentile(merged, 80))
    p95 = float(np.percentile(merged, 95))

    return {
        "p50": p50,
        "p80": p80,
        "p95": p95,
    }


def parse_args(argv: Optional[Iterable[str]] = None) -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train a lightweight intensity-threshold model from NIfTI volumes."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("BratsTestCasesMEN"),
        help="NIfTI directory or file (default: BratsTestCasesMEN)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models_new"),
        help="Folder to write the model (default: models_new)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2_000_000,
        help="Max voxels to keep for percentile estimation (default: 2000000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    return TrainConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        max_samples=int(args.max_samples),
        seed=int(args.seed),
    )


def main() -> int:
    cfg = parse_args()
    files = iter_nifti_files(cfg.input_path)
    if not files:
        raise SystemExit(f"No NIfTI files found under {cfg.input_path}")

    thresholds = train_thresholds(files, max_samples=cfg.max_samples, seed=cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cfg.output_dir / "threshold_model.npz"
    json_path = cfg.output_dir / "threshold_model.json"

    np.savez_compressed(npz_path, **thresholds)
    json_path.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    print("Saved model:")
    print(f"- {npz_path}")
    print(f"- {json_path}")
    print("Thresholds:")
    for k, v in thresholds.items():
        print(f"- {k}: {v:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

