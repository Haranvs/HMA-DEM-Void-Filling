"""
prepare_crpag_inputs_clipped.py
================================
Prepares the three input files required by CRPAG_Code_for_Void_Filling.ipynb
from your clipped study-area rasters.

SOURCE FILES  (inside /Users/haranvs/Downloads/IITJ/area/)
  - Clipped_HMA.tif      → DEM with real voids
  - Clipped_Sentinel.tif → Sentinel-2 imagery (any CRS / resolution)

OUTPUT FILES  (written to  /Users/haranvs/Downloads/IITJ/crpag_inputs/)
  - 8m_HMA_DEM_ext_2.tif   : clipped DEM with voids  (CRPAG "void DEM")
  - Void_Filled_2.tif      : fillnodata reference DEM (CRPAG "complete DEM")
  - Sentinel_Ext_2.tif     : Sentinel reprojected to DEM grid

HOW TO RUN
----------
  cd /Users/haranvs/Downloads/IITJ
  python prepare_crpag_inputs_clipped.py

Requirements:  pip install rasterio scipy numpy
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.fill import fillnodata
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt


# ─────────────────────────────────────────────────────────────────────────────
# PATHS  –  edit only if your files are somewhere else
# ─────────────────────────────────────────────────────────────────────────────
AREA_DIR = Path("/Users/haranvs/Downloads/IITJ/area")

HMA_PATH      = AREA_DIR / "Clipped_HMA.tif"
SENTINEL_PATH = AREA_DIR / "Clipped_Sentinel.tif"

OUT_DIR = Path("/Users/haranvs/Downloads/IITJ/crpag_inputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Output filenames expected by the CRPAG notebook (do NOT rename these)
DEM_OUT      = OUT_DIR / "8m_HMA_DEM_ext_2.tif"
FILLED_OUT   = OUT_DIR / "Void_Filled_2.tif"
SENTINEL_OUT = OUT_DIR / "Sentinel_Ext_2.tif"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def valid_mask(arr: np.ndarray, nodata) -> np.ndarray:
    mask = np.isfinite(arr)
    if nodata is not None:
        mask &= arr != nodata
    return mask


def save_tif(path: Path, arr: np.ndarray, profile: dict, nodata=None,
             compress: bool = True) -> None:
    profile = profile.copy()
    profile.update(dtype="float32", count=1, BIGTIFF="IF_SAFER")
    if compress:
        profile.update(
            compress="deflate", predictor=3,
            tiled=True, blockxsize=256, blockysize=256,
        )
    if nodata is not None:
        profile.update(nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype("float32"), 1)
    print(f"  ✓  saved  {path.name}  ({path.stat().st_size / 1_048_576:.1f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 — sanity-check inputs
# ─────────────────────────────────────────────────────────────────────────────
def check_inputs() -> None:
    print("=" * 70)
    print("Checking input files …")
    ok = True
    for p in (HMA_PATH, SENTINEL_PATH):
        exists = p.exists()
        status = "✓" if exists else "✗  NOT FOUND"
        print(f"  {status}  {p}")
        if not exists:
            ok = False
    if not ok:
        raise FileNotFoundError(
            "\nOne or more input files are missing.  "
            "Check AREA_DIR at the top of this script."
        )
    print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — load the clipped DEM (full raster, no cropping)
# ─────────────────────────────────────────────────────────────────────────────
def load_dem():
    print("=" * 70)
    print("STEP 1 · Loading Clipped_HMA.tif …")
    with rasterio.open(HMA_PATH) as src:
        hma        = src.read(1).astype("float32")
        profile    = src.profile.copy()
        nodata     = src.nodata
        crs        = src.crs
        transform  = src.transform
        print(f"  Shape     : {hma.shape}")
        print(f"  CRS       : {crs}")
        print(f"  Resolution: {src.res}")
        print(f"  Nodata    : {nodata}")

    vm = valid_mask(hma, nodata)
    print(f"  Valid px  : {vm.sum():,}  ({vm.mean():.2%})")
    print(f"  Void  px  : {(~vm).sum():,}  ({(~vm).mean():.2%})")
    if vm.any():
        print(f"  Elev range: {float(hma[vm].min()):.1f} – {float(hma[vm].max()):.1f} m")
    print()
    return hma, profile, nodata, crs, transform


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — write 8m_HMA_DEM_ext_2.tif  (DEM with voids, unchanged)
# ─────────────────────────────────────────────────────────────────────────────
def write_void_dem(hma, profile, nodata) -> None:
    print("=" * 70)
    print("STEP 2 · Writing void DEM → 8m_HMA_DEM_ext_2.tif …")
    save_tif(DEM_OUT, hma, profile, nodata)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — fillnodata → Void_Filled_2.tif  (CRPAG "complete DEM")
# ─────────────────────────────────────────────────────────────────────────────
def create_filled_dem(hma, profile, nodata) -> None:
    print("=" * 70)
    print("STEP 3 · Creating fillnodata reference DEM → Void_Filled_2.tif …")
    print("  (multi-pass: 64 → 192 → 512 → 2048 → nearest-neighbour fallback)")

    filled = hma.copy()
    for dist in [64, 192, 512, 2048]:
        vm_now    = valid_mask(filled, nodata)
        remaining = int((~vm_now).sum())
        if remaining == 0:
            print(f"  pass dist={dist}: no voids left, stopping early")
            break
        filled = fillnodata(
            filled,
            mask=vm_now.astype("uint8"),
            max_search_distance=float(dist),
            smoothing_iterations=0,
        ).astype("float32")
        vm_after = valid_mask(filled, nodata)
        print(f"  pass dist={dist:>5}: {remaining:>10,} → {(~vm_after).sum():>10,} voids")

    # Nearest-neighbour fallback for any still-invalid pixels
    final_vm = valid_mask(filled, nodata)
    leftover = int((~final_vm).sum())
    if leftover:
        print(f"  nearest-neighbour fallback for {leftover:,} remaining pixels …")
        indices = distance_transform_edt(
            ~final_vm, return_distances=False, return_indices=True
        )
        filled[~final_vm] = filled[indices[0][~final_vm], indices[1][~final_vm]]

    remaining_after = int((~valid_mask(filled, nodata)).sum())
    print(f"  Final invalid pixels: {remaining_after:,}")
    save_tif(FILLED_OUT, filled, profile, nodata)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — reproject Sentinel to DEM grid → Sentinel_Ext_2.tif
# ─────────────────────────────────────────────────────────────────────────────
def create_aligned_sentinel(hma_shape, profile, dem_crs, dem_transform) -> None:
    print("=" * 70)
    print("STEP 4 · Reprojecting Clipped_Sentinel.tif → Sentinel_Ext_2.tif …")

    with rasterio.open(SENTINEL_PATH) as src:
        print(f"  Source CRS       : {src.crs}")
        print(f"  Source resolution: {src.res}")
        print(f"  Source shape     : {src.shape}")
        sentinel_aligned = np.zeros(hma_shape, dtype="float32")
        reproject(
            rasterio.band(src, 1),
            sentinel_aligned,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dem_transform,
            dst_crs=dem_crs,
            resampling=Resampling.cubic,
        )

    nonzero = sentinel_aligned != 0
    if nonzero.any():
        print(f"  Aligned range    : {float(sentinel_aligned[nonzero].min()):.2f}"
              f" – {float(sentinel_aligned[nonzero].max()):.2f}")
    else:
        print("  WARNING: aligned Sentinel is all zeros — check CRS / extent overlap")

    sentinel_profile = profile.copy()
    sentinel_profile.update(nodata=0.0)
    save_tif(SENTINEL_OUT, sentinel_aligned, sentinel_profile, 0.0)
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "=" * 70)
    print("  prepare_crpag_inputs_clipped.py")
    print("  Preparing CRPAG input files from Clipped_HMA + Clipped_Sentinel")
    print("=" * 70 + "\n")

    check_inputs()

    hma, profile, nodata, crs, transform = load_dem()
    write_void_dem(hma, profile, nodata)
    create_filled_dem(hma, profile, nodata)
    create_aligned_sentinel(hma.shape, profile, crs, transform)

    print("=" * 70)
    print("ALL DONE  –  files ready for CRPAG notebook:")
    for p in [DEM_OUT, FILLED_OUT, SENTINEL_OUT]:
        print(f"  {p}")
    print()
    print("Next steps:")
    print(f"  1. Upload all three .tif files to Google Drive (or Colab /content/)")
    print(f"  2. In CRPAG_Code_for_Void_Filling.ipynb update the three path variables:")
    print(f"       VOID_DEM_PATH     = '8m_HMA_DEM_ext_2.tif'")
    print(f"       COMPLETE_DEM_PATH = 'Void_Filled_2.tif'")
    print(f"       SENTINEL_PATH     = 'Sentinel_Ext_2.tif'")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
