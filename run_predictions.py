from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class Config:
    input_path: Path
    output_dir: Path
    image_size: int = 128
    slice_index: Optional[int] = None
    model_path: Optional[Path] = None
    model_kind: str = "auto"


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x.astype(np.float32, copy=False)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def iter_nifti_files(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    files = sorted([*p.glob("*.nii"), *p.glob("*.nii.gz")])
    return files


def _try_import_tensorflow():
    try:
        import tensorflow as tf  # type: ignore

        return tf
    except Exception:
        return None


def _try_load_tf_model(model_path: Path):
    tf = _try_import_tensorflow()
    if tf is None:
        return None
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    except Exception:
        return None


def _try_load_threshold_model(model_path: Path):
    try:
        data = np.load(model_path)
        p50 = float(data["p50"])
        p80 = float(data["p80"])
        p95 = float(data["p95"])
        return {"kind": "thresholds", "p50": p50, "p80": p80, "p95": p95}
    except Exception:
        return None


def resize2d(img: np.ndarray, size: int) -> np.ndarray:
    import cv2  # lazy import

    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def heuristic_segment(slice01: np.ndarray) -> np.ndarray:
    """
    Fallback segmentation that produces labels in {0,1,2,3}.
    This is NOT a medical model; it only exists so the project runs end-to-end
    without a trained network present.
    """
    import cv2  # lazy import

    x = (slice01 * 255).astype(np.uint8)

    # Suppress noise a bit.
    x_blur = cv2.GaussianBlur(x, (5, 5), 0)

    # Otsu threshold to get a coarse foreground.
    _, fg = cv2.threshold(x_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Clean up with morphology.
    kernel = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    fg01 = (fg > 0).astype(np.uint8)

    # Split foreground into 3 bands by intensity percentiles.
    vals = slice01[fg01.astype(bool)]
    if vals.size == 0:
        return np.zeros_like(fg01, dtype=np.uint8)

    p50 = float(np.percentile(vals, 50))
    p80 = float(np.percentile(vals, 80))

    labels = np.zeros_like(fg01, dtype=np.uint8)
    labels[(fg01 == 1) & (slice01 >= p50) & (slice01 < p80)] = 1
    labels[(fg01 == 1) & (slice01 >= p80)] = 2
    labels[(fg01 == 1) & (slice01 >= min(0.95, p80 + 0.05))] = 3
    return labels


def threshold_segment(slice01: np.ndarray, thresholds: dict) -> np.ndarray:
    import cv2  # lazy import

    x = (slice01 * 255).astype(np.uint8)
    x_blur = cv2.GaussianBlur(x, (5, 5), 0)
    _, fg = cv2.threshold(x_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg01 = (fg > 0).astype(np.uint8)

    p50 = float(thresholds["p50"])
    p80 = float(thresholds["p80"])
    p95 = float(thresholds["p95"])

    labels = np.zeros_like(fg01, dtype=np.uint8)
    labels[(fg01 == 1) & (slice01 >= p50) & (slice01 < p80)] = 1
    labels[(fg01 == 1) & (slice01 >= p80) & (slice01 < p95)] = 2
    labels[(fg01 == 1) & (slice01 >= p95)] = 3
    return labels


def predict_mask(model, slice01: np.ndarray, image_size: int) -> np.ndarray:
    # If we have a threshold model, use it.
    if isinstance(model, dict) and model.get("kind") == "thresholds":
        return threshold_segment(slice01, model)

    # If we have a TF model, use it.
    if model is None:
        return heuristic_segment(slice01)

    import numpy as _np

    x = resize2d(slice01, image_size)
    x = x[_np.newaxis, ..., _np.newaxis].astype(_np.float32)
    pred = model.predict(x, verbose=0)[0]  # (H,W,C)
    return _np.argmax(pred, axis=-1).astype(_np.uint8)


def save_figure(
    slice01: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    img_rgb = np.stack([slice01] * 3, axis=-1)

    # Colors: class 1 blue, class 2 yellow, class 3 red (matching the notebook).
    red = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    blue = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    yellow = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
    red[pred_mask == 3] = (255, 0, 0)
    blue[pred_mask == 1] = (0, 0, 255)
    yellow[pred_mask == 2] = (255, 255, 0)

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    axs[0].imshow(img_rgb, cmap="gray")
    axs[0].set_title(title)
    axs[1].imshow(red)
    axs[1].set_title("Enhancing Tumor (Red)")
    axs[2].imshow(blue)
    axs[2].set_title("Non-Enhancing Tumor (Blue)")
    axs[3].imshow(yellow)
    axs[3].set_title("FLAIR Hyperintensity (Yellow)")
    for ax in axs:
        ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_nifti_volume(path: Path) -> np.ndarray:
    import nibabel as nib

    vol = nib.load(str(path)).get_fdata()
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume, got shape {vol.shape} for {path}")
    return vol


def choose_slice_index(vol: np.ndarray, forced: Optional[int]) -> int:
    d = vol.shape[2]
    if forced is not None:
        return int(np.clip(forced, 0, d - 1))
    return d // 2


def run_one(nifti_path: Path, cfg: Config, model) -> Path:
    vol = load_nifti_volume(nifti_path)
    idx = choose_slice_index(vol, cfg.slice_index)
    slice2d = normalize01(vol[:, :, idx])

    pred = predict_mask(model, slice2d, cfg.image_size)
    out_name = f"Output_{nifti_path.stem}_slice{idx}.png".replace(".nii", "")
    out_path = cfg.output_dir / out_name
    save_figure(slice2d, pred, out_path, title=f"{nifti_path.name} (slice {idx})")
    return out_path


def parse_args(argv: Optional[Iterable[str]] = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Run tumor overlay prediction/visualization on NIfTI files."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("BratsTestCasesMEN"),
        help="NIfTI file or directory (default: BratsTestCasesMEN)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Ouput Results"),
        help='Output directory (default: "Ouput Results")',
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional model path: TensorFlow (.h5/.keras) or threshold model (.npz). If missing/unloadable, uses heuristic fallback.",
    )
    parser.add_argument(
        "--model-kind",
        type=str,
        default="auto",
        choices=["auto", "tf", "thresholds"],
        help="How to interpret --model (default: auto)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Inference resize (default: 128)",
    )
    parser.add_argument(
        "--slice-index",
        type=int,
        default=None,
        help="Which axial slice to render (default: middle slice)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    return Config(
        input_path=args.input,
        output_dir=args.output,
        image_size=int(args.image_size),
        slice_index=args.slice_index,
        model_path=args.model,
        model_kind=str(args.model_kind),
    )


def main() -> int:
    cfg = parse_args()
    files = iter_nifti_files(cfg.input_path)
    if not files:
        raise SystemExit(f"No NIfTI files found under {cfg.input_path}")

    model = None
    if cfg.model_path is not None:
        if cfg.model_kind == "thresholds" or (
            cfg.model_kind == "auto" and cfg.model_path.suffix.lower() == ".npz"
        ):
            model = _try_load_threshold_model(cfg.model_path)
        else:
            model = _try_load_tf_model(cfg.model_path)

    wrote: list[Path] = []
    for f in files:
        wrote.append(run_one(f, cfg, model))

    print("Wrote:")
    for p in wrote:
        print(f"- {p}")
    if cfg.model_path is not None and model is None:
        print(
            "Note: model could not be loaded. "
            "Used heuristic fallback segmentation."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

