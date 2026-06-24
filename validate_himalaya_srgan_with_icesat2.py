#!/usr/bin/env python3
"""Validate the Himalayan-trained SRGAN DEM against ICESat-2 and baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


BASE = Path(__file__).resolve().parent
AREA = BASE / "area"
TRAINED_DEM = AREA / "HMA_8m_SR_SRGAN_Himalaya_Trained.tif"
PRETRAINED_DEM = AREA / "HMA_8m_SR_SRGAN_pretrained.tif"
FILLED_DEM = AREA / "HMA_8m_FeatureFused_Filled.tif"
ORIGINAL_DEM = AREA / "Clipped_HMA.tif"
COP30_DEM = AREA / "Copernicus_GLO30.tif"
ICESAT2_DIR = BASE / "icesat2"
OUT_JSON = AREA / "himalaya_srgan_icesat2_validation_report.json"
OUT_CSV = AREA / "himalaya_srgan_icesat2_validation_points.csv"
OUT_PLOT = AREA / "himalaya_srgan_icesat2_validation_plot.png"

sys.path.insert(0, str(BASE))
from validate_with_icesat2 import (  # noqa: E402
    compute_metrics,
    dem_bbox_wgs84,
    load_all_atl06,
    sample_dem_at_points,
)


def make_aligned_copernicus() -> Path:
    """Align COP30 to the HMA 8m grid for a fair bilinear baseline."""
    out = AREA / "Copernicus_GLO30_bilinear_on_HMA8m_grid.tif"
    if out.exists():
        return out

    with rasterio.open(TRAINED_DEM) as ref:
        profile = ref.profile.copy()
        dst = np.full((ref.height, ref.width), np.nan, dtype="float32")
        dst_transform = ref.transform
        dst_crs = ref.crs

    with rasterio.open(COP30_DEM) as src:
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
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
    with rasterio.open(out, "w", **profile) as dst_file:
        dst_file.write(dst, 1)
    return out


def score_group(
    results: dict,
    name: str,
    mask: np.ndarray,
    ref: np.ndarray,
    samples: dict[str, np.ndarray],
) -> None:
    if int(mask.sum()) < 10:
        return
    results[name] = {}
    print(f"\n{'=' * 64}\n{name.upper()} ({int(mask.sum()):,} points)\n{'=' * 64}")
    for method, values in samples.items():
        valid = mask & np.isfinite(values) & np.isfinite(ref)
        if int(valid.sum()) < 10:
            print(f"\n  Skipping {method}: only {int(valid.sum())} valid points in this subset.")
            continue
        results[name][method] = compute_metrics(values[valid], ref[valid], method)


def main() -> None:
    required = [TRAINED_DEM, FILLED_DEM, ORIGINAL_DEM, COP30_DEM, ICESAT2_DIR]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    cop_bilinear = make_aligned_copernicus()
    bbox = dem_bbox_wgs84(TRAINED_DEM)
    df = load_all_atl06(ICESAT2_DIR, bbox)
    lons = df["lon"].values
    lats = df["lat"].values
    ref = df["h_li"].values.astype("float32")

    original = sample_dem_at_points(ORIGINAL_DEM, lons, lats)
    samples = {
        "SRGAN Himalayan-trained": sample_dem_at_points(TRAINED_DEM, lons, lats),
        "Feature-Fused filled DEM": sample_dem_at_points(FILLED_DEM, lons, lats),
        "Copernicus bilinear": sample_dem_at_points(cop_bilinear, lons, lats),
        "Original HMA": original,
    }
    if PRETRAINED_DEM.exists():
        samples["SRGAN old pretrained"] = sample_dem_at_points(PRETRAINED_DEM, lons, lats)

    valid_ref = np.isfinite(ref) & np.isfinite(samples["SRGAN Himalayan-trained"])
    is_void = ~np.isfinite(original)
    results = {}
    score_group(results, "all_points", valid_ref, ref, samples)
    score_group(results, "void_pixels", valid_ref & is_void, ref, samples)
    score_group(results, "nonvoid_pixels", valid_ref & ~is_void, ref, samples)

    df["is_void"] = is_void
    for method, values in samples.items():
        key = method.lower().replace("-", "_").replace(" ", "_")
        df[key] = values
        df[f"{key}_error_m"] = values - ref
    df.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(results, indent=2))

    trained_err = samples["SRGAN Himalayan-trained"] - ref
    fill_err = samples["Feature-Fused filled DEM"] - ref
    cop_err = samples["Copernicus bilinear"] - ref
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=130)

    axes[0].scatter(
        ref[~is_void],
        samples["SRGAN Himalayan-trained"][~is_void],
        s=3,
        alpha=0.35,
        label="Non-void",
    )
    axes[0].scatter(
        ref[is_void],
        samples["SRGAN Himalayan-trained"][is_void],
        s=4,
        alpha=0.45,
        label="Void",
    )
    lo, hi = np.nanpercentile(ref, [1, 99])
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[0].set(
        title="Himalayan-trained SRGAN vs ICESat-2",
        xlabel="ICESat-2 h_li (m)",
        ylabel="SRGAN DEM (m)",
    )
    axes[0].legend()

    finite = np.isfinite(trained_err) & np.isfinite(fill_err) & np.isfinite(cop_err)
    axes[1].hist(cop_err[finite], bins=80, alpha=0.45, label="Copernicus", range=(-300, 300))
    axes[1].hist(fill_err[finite], bins=80, alpha=0.45, label="Feature-Fused", range=(-300, 300))
    axes[1].hist(trained_err[finite], bins=80, alpha=0.45, label="Trained SRGAN", range=(-300, 300))
    axes[1].set(title="Error distributions", xlabel="DEM - ICESat-2 (m)", ylabel="Count")
    axes[1].legend()

    spatial = axes[2].scatter(df["lon"], df["lat"], c=trained_err, cmap="coolwarm", s=6, vmin=-150, vmax=150)
    axes[2].set(title="Trained SRGAN spatial errors", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(spatial, ax=axes[2], label="SRGAN - ICESat-2 (m)")

    fig.tight_layout()
    fig.savefig(OUT_PLOT, bbox_inches="tight")
    print(f"\nSaved report: {OUT_JSON}")
    print(f"Saved points: {OUT_CSV}")
    print(f"Saved plot:   {OUT_PLOT}")


if __name__ == "__main__":
    main()
