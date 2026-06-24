#!/usr/bin/env python3
"""Build a conservative 8m hybrid DEM for susceptibility mapping.

Priority:
  1. Preserve valid original HMA 8m elevations.
  2. Fill original-HMA voids with Copernicus GLO-30 bilinear values.
  3. Use Feature-Fused values only where Copernicus is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


BASE = Path(__file__).resolve().parent
AREA = BASE / "area"
ORIGINAL_DEM = AREA / "Clipped_HMA.tif"
FULL_COP30_DEM = AREA / "Copernicus_GLO30_full_coverage.tif"
COP30_DEM = FULL_COP30_DEM if FULL_COP30_DEM.exists() else AREA / "Copernicus_GLO30.tif"
FILLED_DEM = AREA / "HMA_8m_FeatureFused_Filled.tif"
ALIGNED_COP30 = AREA / "Copernicus_GLO30_bilinear_on_HMA8m_grid.tif"
OUT_DEM = AREA / "HMA_8m_Hybrid_Original_Copernicus_FeatureFused.tif"
OUT_SOURCE = AREA / "HMA_8m_Hybrid_source_map.tif"


def valid_values(arr: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        valid &= arr != nodata
    return valid & (arr > -1000) & (arr < 9000)


def align_copernicus(profile: dict, shape: tuple[int, int]) -> np.ndarray:
    """Align native Copernicus GLO-30 to the original HMA 8m grid."""
    aligned = np.full(shape, np.nan, dtype="float32")
    with rasterio.open(COP30_DEM) as src:
        source = src.read(1).astype("float32")
        source_valid = valid_values(source, src.nodata)
        source[~source_valid] = np.nan
        reproject(
            source=source,
            destination=aligned,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profile["transform"],
            dst_crs=profile["crs"],
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    cop_profile = profile.copy()
    cop_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate", predictor=3)
    with rasterio.open(ALIGNED_COP30, "w", **cop_profile) as dst:
        dst.write(aligned, 1)
    return aligned


def main() -> None:
    for path in [ORIGINAL_DEM, COP30_DEM, FILLED_DEM]:
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    with rasterio.open(ORIGINAL_DEM) as src:
        original = src.read(1).astype("float32")
        original_valid = valid_values(original, src.nodata)
        profile = src.profile.copy()
        shape = (src.height, src.width)

    print("Aligning Copernicus GLO-30 to the HMA 8m grid...")
    cop = align_copernicus(profile, shape)
    cop_valid = valid_values(cop, np.nan)

    with rasterio.open(FILLED_DEM) as src:
        if (src.height, src.width) != shape or src.transform != profile["transform"] or src.crs != profile["crs"]:
            raise ValueError("Feature-Fused DEM does not match the original HMA grid.")
        fused = src.read(1).astype("float32")
        fused_valid = valid_values(fused, src.nodata)

    # Source codes: 1=original HMA, 2=Copernicus bilinear, 3=Feature-Fused fallback, 0=unfilled.
    hybrid = np.full(shape, np.nan, dtype="float32")
    source_map = np.zeros(shape, dtype="uint8")

    hybrid[original_valid] = original[original_valid]
    source_map[original_valid] = 1

    use_cop = ~original_valid & cop_valid
    hybrid[use_cop] = cop[use_cop]
    source_map[use_cop] = 2

    use_fused = ~original_valid & ~cop_valid & fused_valid
    hybrid[use_fused] = fused[use_fused]
    source_map[use_fused] = 3

    still_missing = ~np.isfinite(hybrid)
    total = hybrid.size
    print("\nHybrid DEM source summary")
    print(f"  Original HMA 8m values       : {int(original_valid.sum()):,} ({100 * original_valid.sum() / total:.2f}%)")
    print(f"  Copernicus bilinear fills    : {int(use_cop.sum()):,} ({100 * use_cop.sum() / total:.2f}%)")
    print(f"  Feature-Fused fallback fills : {int(use_fused.sum()):,} ({100 * use_fused.sum() / total:.2f}%)")
    print(f"  Pixels still missing         : {int(still_missing.sum()):,} ({100 * still_missing.sum() / total:.4f}%)")

    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate", predictor=3)
    with rasterio.open(OUT_DEM, "w", **out_profile) as dst:
        dst.write(hybrid, 1)

    source_profile = profile.copy()
    source_profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
    with rasterio.open(OUT_SOURCE, "w", **source_profile) as dst:
        dst.write(source_map, 1)

    print(f"\nSaved hybrid DEM : {OUT_DEM}")
    print(f"Saved source map : {OUT_SOURCE}")


if __name__ == "__main__":
    main()
