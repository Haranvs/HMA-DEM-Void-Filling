from pathlib import Path

import numpy as np
import rasterio
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "crpag_tile570_colab_inputs"
OUT.mkdir(exist_ok=True)

DEM_PATH = ROOT / "HMA_DEM8m_MOS_20170716_tile-570.tif"
SENTINEL_PATH = ROOT / "Sentinel_B4.tif"

# Clean 2048x2048 crop found by scanning tile 570.
ROW = 8704
COL = 5120
SIZE = 2048


def valid_mask(arr, nodata):
    mask = np.isfinite(arr)
    if nodata is not None:
        mask &= arr != nodata
    return mask


def save_tif(path, arr, profile, nodata=None):
    profile = profile.copy()
    profile.update(dtype="float32", count=1)
    if nodata is not None:
        profile.update(nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype("float32"), 1)


def main():
    print("=" * 72)
    print("Creating CRPAG inputs from tile 570")
    print("=" * 72)

    with rasterio.open(DEM_PATH) as src:
        window = Window(COL, ROW, SIZE, SIZE)
        dem = src.read(1, window=window).astype("float32")
        profile = src.profile.copy()
        profile.update(
            height=SIZE,
            width=SIZE,
            transform=rasterio.windows.transform(window, src.transform),
            dtype="float32",
            count=1,
        )
        nodata = src.nodata
        dem_crs = src.crs
        dem_transform = profile["transform"]

    valid = valid_mask(dem, nodata)
    void = ~valid
    print(f"DEM crop: {dem.shape}")
    print(f"Crop row/col: row={ROW}, col={COL}, size={SIZE}")
    print(f"Valid pixels: {valid.sum():,} ({valid.mean():.2%})")
    print(f"Void pixels:  {void.sum():,} ({void.mean():.2%})")
    print(f"Elevation range: {float(dem[valid].min()):.2f} - {float(dem[valid].max()):.2f} m")

    dem_out = OUT / "8m_HMA_DEM_ext_2.tif"
    save_tif(dem_out, dem, profile, nodata)
    print(f"Saved DEM with voids: {dem_out}")

    print("\nAligning Sentinel_B4 to DEM crop grid...")
    sentinel = np.zeros_like(dem, dtype="float32")
    with rasterio.open(SENTINEL_PATH) as src:
        reproject(
            rasterio.band(src, 1),
            sentinel,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dem_transform,
            dst_crs=dem_crs,
            resampling=Resampling.cubic,
        )
        print(f"Original Sentinel shape: {src.shape}, CRS: {src.crs}, res: {src.res}")

    sentinel_profile = profile.copy()
    sentinel_profile.update(nodata=0.0)
    sentinel_out = OUT / "Sentinel_Ext_2.tif"
    save_tif(sentinel_out, sentinel, sentinel_profile, 0.0)
    sentinel_nonzero = sentinel != 0
    print(f"Aligned Sentinel range: {float(sentinel[sentinel_nonzero].min()):.2f} - {float(sentinel[sentinel_nonzero].max()):.2f}")
    print(f"Saved aligned Sentinel: {sentinel_out}")

    print("\nCreating filled reference DEM using fillnodata + nearest fallback...")
    filled = dem.copy()
    for i, dist in enumerate([64, 192, 512, 2048], start=1):
        valid_now = valid_mask(filled, nodata)
        remaining = int((~valid_now).sum())
        if remaining == 0:
            print(f"Pass {i}: no remaining voids")
            break
        filled = fillnodata(
            filled,
            mask=valid_now.astype("uint8"),
            max_search_distance=float(dist),
            smoothing_iterations=0,
        ).astype("float32")
        valid_after = valid_mask(filled, nodata)
        print(f"Pass {i} search={dist}: {remaining:,} -> {(~valid_after).sum():,} voids")

    final_valid = valid_mask(filled, nodata)
    if not final_valid.all():
        remaining = int((~final_valid).sum())
        print(f"Nearest fallback for {remaining:,} remaining pixels")
        indices = distance_transform_edt(~final_valid, return_distances=False, return_indices=True)
        filled[~final_valid] = filled[indices[0][~final_valid], indices[1][~final_valid]]

    filled_out = OUT / "Void_Filled_2.tif"
    save_tif(filled_out, filled, profile, nodata)
    print(f"Final invalid pixels: {(~valid_mask(filled, nodata)).sum():,}")
    print(f"Saved filled reference DEM: {filled_out}")

    print("\nFiles ready for CRPAG Colab upload:")
    for path in [dem_out, filled_out, sentinel_out]:
        print(f"  {path.name}  ({path.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
