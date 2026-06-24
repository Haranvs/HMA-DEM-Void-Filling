#!/usr/bin/env python3
"""
Run the pretrained DEM SRGAN generator on a georeferenced DEM.

The historical SRGAN was trained on 64x64 DEM patches after synthetic 4x
degradation and nearest-neighbour expansion back to the HR grid. For inference,
the input DEM is therefore aligned to the requested output grid first, then
processed in overlapping 64x64 patches using the original patch-max scaling.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from rasterio.warp import reproject


ROOT = Path(__file__).resolve().parent
SRGAN_DIR = ROOT / "DEM SR" / "srgan"
sys.path.insert(0, str(SRGAN_DIR))

from models9 import Generator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "area" / "Copernicus_GLO30.tif",
        help="Input low-resolution Copernicus DEM.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "area" / "Clipped_HMA.tif",
        help="Raster defining the exact output grid.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=SRGAN_DIR / "checkpoints-p64-b16" / "generator_final_099.pth",
        help="Pretrained SRGAN generator checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "area" / "HMA_8m_SR_SRGAN_pretrained.tif",
        help="Output GeoTIFF.",
    )
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--overlap", type=int, default=32)
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def starts(length: int, patch_size: int, overlap: int) -> list[int]:
    step = patch_size - overlap
    positions = list(range(0, max(length - patch_size + 1, 1), step))
    last = max(length - patch_size, 0)
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def align_input_to_reference(input_path: Path, reference_path: Path):
    with rasterio.open(reference_path) as ref:
        profile = ref.profile.copy()
        dst = np.full((ref.height, ref.width), np.nan, dtype="float32")
        dst_transform = ref.transform
        dst_crs = ref.crs

    with rasterio.open(input_path) as src:
        src_arr = src.read(1).astype("float32")
        if src.nodata is not None:
            src_arr[src_arr == src.nodata] = np.nan
        reproject(
            source=src_arr,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )

    if not np.isfinite(dst).any():
        raise RuntimeError("Aligned Copernicus DEM contains no valid pixels.")

    # Fill only edge gaps introduced by reprojection.
    from scipy.ndimage import distance_transform_edt

    invalid = ~np.isfinite(dst)
    if invalid.any():
        _, indices = distance_transform_edt(invalid, return_indices=True)
        dst = dst[tuple(indices)]
    return dst.astype("float32"), profile


def infer(
    aligned_dem: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    patch_size: int,
    overlap: int,
) -> np.ndarray:
    height, width = aligned_dem.shape
    output = np.zeros((height, width), dtype="float32")
    count = np.zeros((height, width), dtype="float32")
    row_starts = starts(height, patch_size, overlap)
    col_starts = starts(width, patch_size, overlap)
    total = len(row_starts) * len(col_starts)
    done = 0

    model.eval()
    with torch.no_grad():
        for row in row_starts:
            for col in col_starts:
                patch = aligned_dem[row : row + patch_size, col : col + patch_size]
                scale = max(float(np.max(patch)), 1.0)

                # Original training normalization: DEM/base_max, then [0,1] -> [-1,1].
                normalized = 2.0 * (patch / scale) - 1.0
                tensor = torch.from_numpy(normalized[None, None]).float().to(device)
                pred = model(tensor).detach().cpu().numpy()[0, 0]

                # Undo [-1,1] scaling and patch-max scaling.
                pred = ((pred + 1.0) / 2.0) * scale
                output[row : row + patch_size, col : col + patch_size] += pred
                count[row : row + patch_size, col : col + patch_size] += 1.0

                done += 1
                if done % 500 == 0 or done == total:
                    print(f"Inference patches: {done}/{total}")

    return output / np.maximum(count, 1.0)


def main() -> None:
    args = parse_args()
    for path in [args.input, args.reference, args.weights]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    device = get_device()
    print("Device:", device)
    print("Input:", args.input)
    print("Reference grid:", args.reference)
    print("Weights:", args.weights)

    aligned_dem, profile = align_input_to_reference(args.input, args.reference)
    print("Aligned DEM shape:", aligned_dem.shape)

    model = Generator(16, 4).to(device)
    state_dict = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    result = infer(aligned_dem, model, device, args.patch_size, args.overlap)

    profile.update(
        dtype="float32",
        count=1,
        nodata=None,
        compress="deflate",
        predictor=3,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.output, "w", **profile) as dst:
        dst.write(result.astype("float32"), 1)

    print("Saved:", args.output)
    print("Output range:", float(np.min(result)), float(np.max(result)))


if __name__ == "__main__":
    main()
