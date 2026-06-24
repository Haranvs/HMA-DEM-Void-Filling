#!/usr/bin/env python3
"""Validate the conservative hybrid DEM against ICESat-2 ATL06 points."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
AREA = BASE / "area"
ICESAT2_DIR = BASE / "icesat2"
HYBRID_DEM = AREA / "HMA_8m_Hybrid_Original_Copernicus_FeatureFused.tif"
SOURCE_MAP = AREA / "HMA_8m_Hybrid_source_map.tif"
ORIGINAL_DEM = AREA / "Clipped_HMA.tif"
OUT_JSON = AREA / "hybrid_icesat2_validation_report.json"

sys.path.insert(0, str(BASE))
from validate_with_icesat2 import (  # noqa: E402
    compute_metrics,
    dem_bbox_wgs84,
    load_all_atl06,
    sample_dem_at_points,
)


def score(label: str, pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> dict | None:
    valid = mask & np.isfinite(pred) & np.isfinite(ref)
    if int(valid.sum()) < 10:
        print(f"\nSkipping {label}: only {int(valid.sum())} valid points.")
        return None
    return compute_metrics(pred[valid], ref[valid], label)


def main() -> None:
    for path in [ICESAT2_DIR, HYBRID_DEM, SOURCE_MAP, ORIGINAL_DEM]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    df = load_all_atl06(ICESAT2_DIR, dem_bbox_wgs84(HYBRID_DEM))
    lons = df["lon"].values
    lats = df["lat"].values
    ref = df["h_li"].values.astype("float32")
    hybrid = sample_dem_at_points(HYBRID_DEM, lons, lats)
    original = sample_dem_at_points(ORIGINAL_DEM, lons, lats)
    source = sample_dem_at_points(SOURCE_MAP, lons, lats)

    all_points = np.isfinite(ref) & np.isfinite(hybrid)
    void_points = all_points & ~np.isfinite(original)
    nonvoid_points = all_points & np.isfinite(original)
    cop_fills = all_points & (source == 2)
    fused_fallbacks = all_points & (source == 3)

    print(f"\n{'=' * 64}\nHYBRID DEM VALIDATION\n{'=' * 64}")
    results = {
        "all_points": score("Hybrid DEM - all points", hybrid, ref, all_points),
        "void_pixels": score("Hybrid DEM - original HMA void pixels", hybrid, ref, void_points),
        "nonvoid_pixels": score("Hybrid DEM - original HMA valid pixels", hybrid, ref, nonvoid_points),
        "copernicus_fill_pixels": score("Hybrid DEM - Copernicus fill pixels", hybrid, ref, cop_fills),
        "feature_fused_fallback_pixels": score("Hybrid DEM - Feature-Fused fallback pixels", hybrid, ref, fused_fallbacks),
    }
    results["point_counts"] = {
        "all_points": int(all_points.sum()),
        "void_pixels": int(void_points.sum()),
        "nonvoid_pixels": int(nonvoid_points.sum()),
        "copernicus_fill_pixels": int(cop_fills.sum()),
        "feature_fused_fallback_pixels": int(fused_fallbacks.sum()),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved report: {OUT_JSON}")


if __name__ == "__main__":
    main()
