import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from rasterio.fill import fillnodata
from scipy.ndimage import distance_transform_edt
import numpy as np
import os

NOTEBOOK_DIR = "/Users/haranvs/Downloads/IITJ/CRPAG-Code-of-Computer-Vision-for-DEM-void-filling-main"
IITJ_DIR = "/Users/haranvs/Downloads/IITJ"

hma_path = "/Users/haranvs/Downloads/IITJ/HMA_DEM8m_MOS_20170716_tile-468.tif"
sentinel_path = ("/Users/haranvs/Downloads/IITJ/S2A_MSIL2A_20260518T054251_N0512_R005_T43SDS_20260518T085615.SAFE/"
                 "GRANULE/L2A_T43SDS_A056945_20260518T054247/IMG_DATA/R10m/T43SDS_20260518T054251_B03_10m.jp2")

row, col, width, height = 0, 1536, 2048, 2048

# =========================================================
# STEP 1: Extract DEM clip
# =========================================================
print("=" * 70)
print("STEP 1: Extracting HMA DEM clip (2048x2048)")
print("=" * 70)

with rasterio.open(hma_path) as src:
    win = Window(col, row, width, height)
    small_dem = src.read(1, window=win).astype(np.float32)
    small_transform = rasterio.windows.transform(win, src.transform)
    small_crs = src.crs
    small_nodata = src.nodata
    small_meta = src.meta.copy()
    small_meta.update({'height': height, 'width': width,
                        'transform': small_transform, 'crs': small_crs,
                        'dtype': 'float32'})

void_mask = (small_dem == small_nodata) | np.isnan(small_dem)
valid_mask = ~void_mask
print(f"  Shape: {small_dem.shape}")
print(f"  Valid pixels: {valid_mask.sum():,} ({valid_mask.mean():.1%})")
print(f"  Void pixels:  {void_mask.sum():,} ({void_mask.mean():.1%})")

for d in [NOTEBOOK_DIR, IITJ_DIR]:
    with rasterio.open(os.path.join(d, "8m_HMA_DEM_ext_2.tif"), 'w', **small_meta) as dst:
        dst.write(small_dem, 1)
print("  Saved: 8m_HMA_DEM_ext_2.tif ✓")

# =========================================================
# STEP 2: Reproject and align Sentinel-2 Band 3
# =========================================================
print("\n" + "=" * 70)
print("STEP 2: Reprojecting and aligning Sentinel-2 Band 3")
print("=" * 70)

sentinel_aligned = np.zeros((height, width), dtype=np.float32)
with rasterio.open(sentinel_path) as src:
    reproject(
        source=rasterio.band(src, 1),
        destination=sentinel_aligned,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=small_transform,
        dst_crs=small_crs,
        resampling=Resampling.cubic
    )
    print(f"  Original Sentinel CRS: {src.crs}")

print(f"  Reprojected to DEM CRS, shape: {sentinel_aligned.shape}")
print(f"  Sentinel value range: {sentinel_aligned.min():.0f} - {sentinel_aligned.max():.0f}")

sentinel_meta = small_meta.copy()
sentinel_meta.update({'dtype': 'float32', 'nodata': 0.0})
for d in [NOTEBOOK_DIR, IITJ_DIR]:
    with rasterio.open(os.path.join(d, "Sentinel_Ext_2.tif"), 'w', **sentinel_meta) as dst:
        dst.write(sentinel_aligned, 1)
print("  Saved: Sentinel_Ext_2.tif ✓")

# =========================================================
# STEP 3: Generate complete reference DEM via fillnodata
# =========================================================
print("\n" + "=" * 70)
print("STEP 3: Generating complete reference DEM (Void_Filled_2.tif)")
print("=" * 70)

filled_dem = small_dem.copy()

# Multiple passes with increasing search distance
for i, dist in enumerate([50, 150, 500, 2000], 1):
    valid = (filled_dem != small_nodata) & (~np.isnan(filled_dem))
    n_voids = int((~valid).sum())
    if n_voids == 0:
        print(f"  Pass {i}: No remaining voids, stopping.")
        break
    filled_dem = fillnodata(filled_dem, mask=valid.astype(np.uint8),
                            max_search_distance=float(dist))
    valid_after = (filled_dem != small_nodata) & (~np.isnan(filled_dem))
    remaining = int((~valid_after).sum())
    print(f"  Pass {i} (search_dist={dist}): {n_voids:,} → {remaining:,} voids remaining")

# Final fallback: nearest-neighbor via scipy for any truly isolated voids
still_void = (filled_dem == small_nodata) | np.isnan(filled_dem)
if still_void.any():
    print(f"  Final fallback: {still_void.sum():,} remaining voids → nearest-neighbor fill")
    # Use distance_transform_edt to find nearest valid pixel for remaining voids
    valid_final = ~still_void
    indices = distance_transform_edt(~valid_final, return_distances=False, return_indices=True)
    filled_dem[still_void] = filled_dem[indices[0][still_void], indices[1][still_void]]

remaining_final = int(((filled_dem == small_nodata) | np.isnan(filled_dem)).sum())
print(f"  Final void count: {remaining_final}")

for d in [NOTEBOOK_DIR, IITJ_DIR]:
    with rasterio.open(os.path.join(d, "Void_Filled_2.tif"), 'w', **small_meta) as dst:
        dst.write(filled_dem, 1)
print("  Saved: Void_Filled_2.tif ✓")

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)
print("Files ready for notebook execution:")
print(f"  → 8m_HMA_DEM_ext_2.tif  (DEM with real voids,  {void_mask.mean():.1%} voids)")
print(f"  → Void_Filled_2.tif      (complete reference DEM, 0 voids)")
print(f"  → Sentinel_Ext_2.tif     (aligned Sentinel-2 Band 3)")
print("All files written to both:")
print(f"  {NOTEBOOK_DIR}")
print(f"  {IITJ_DIR}")
