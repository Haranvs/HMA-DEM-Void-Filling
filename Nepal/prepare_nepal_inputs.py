"""
prepare_nepal_inputs.py
=======================
Prepares all input files for Advanced_FeatureFused_DEM_VoidFilling.ipynb
for the Nepal study area.

What it does:
  1. Merges two HMA tiles (tile-642 + tile-675) into one seamless 8m DEM
  2. For each Sentinel-2 band (B02, B03, B04, B08):
       - Mosaics all 5 available Sentinel SAFE tiles
       - Reprojects + clips to exactly the merged HMA grid
       - Saves as clean GeoTIFF
  3. Writes everything into Nepal/input/ folder

OUTPUT files in Nepal/input/:
  Merged_HMA.tif      <- merged HMA 8m DEM with voids
  S2_B2_Blue.tif      <- Sentinel-2 B02 mosaicked + clipped to HMA extent
  S2_B3_Green.tif     <- Sentinel-2 B03
  S2_B4_Red.tif       <- Sentinel-2 B04
  S2_B8_NIR.tif       <- Sentinel-2 B08

HOW TO RUN:
  cd /Users/haranvs/Downloads/IITJ
  source venv/bin/activate
  python Nepal/prepare_nepal_inputs.py
"""

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import rasterio
import rasterio.io
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling, transform_bounds
from scipy.ndimage import distance_transform_edt

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
NEPAL   = Path('/Users/haranvs/Downloads/IITJ/Nepal')
OUT_DIR = NEPAL / 'input'
OUT_DIR.mkdir(exist_ok=True)

HMA_TILES = sorted(NEPAL.glob('HMA_DEM8m_MOS_*.tif'))

# Only L2A SAFE folders (have R10m bands) — skip L1C
SAFE_DIRS = [
    NEPAL / 'S2B_MSIL2A_20260519T045659_N0512_R119_T45RTN_20260519T084811.SAFE',
    NEPAL / 'S2C_MSIL2A_20260424T045701_N0512_R119_T45RTM_20260424T100818.SAFE',
    NEPAL / 'S2C_MSIL2A_20260424T045701_N0512_R119_T45RUM_20260424T100818.SAFE',
    NEPAL / 'S2C_MSIL2A_20260504T045701_N0512_R119_T45RTL_20260504T100709.SAFE',
    NEPAL / 'S2C_MSIL2A_20260504T045701_N0512_R119_T45RUL_20260504T100709.SAFE',
]

BANDS = [
    ('B02_10m.jp2', 'S2_B2_Blue.tif'),
    ('B03_10m.jp2', 'S2_B3_Green.tif'),
    ('B04_10m.jp2', 'S2_B4_Red.tif'),
    ('B08_10m.jp2', 'S2_B8_NIR.tif'),
]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def nn_fill(arr):
    """Nearest-neighbour fill for NaN pixels (reprojection edge fill)."""
    invalid = ~np.isfinite(arr)
    if not invalid.any():
        return arr
    idx = distance_transform_edt(invalid, return_distances=False,
                                  return_indices=True)
    out = arr.copy()
    out[invalid] = arr[idx[0][invalid], idx[1][invalid]]
    return out


def save_tif(path, arr, profile, nodata=np.nan):
    p = profile.copy()
    p.update(dtype='float32', count=1, nodata=nodata,
             compress='deflate', predictor=3,
             tiled=True, blockxsize=256, blockysize=256,
             BIGTIFF='IF_SAFER')
    with rasterio.open(str(path), 'w', **p) as dst:
        dst.write(arr.astype('float32'), 1)
    print(f"    Saved -> {path.name}  "
          f"({path.stat().st_size / 1_048_576:.1f} MB)")


def find_band(safe_dir, suffix):
    """Find a band jp2 file inside a SAFE folder R10m directory."""
    matches = list(safe_dir.rglob(f'*{suffix}'))
    r10 = [p for p in matches if 'R10m' in str(p)]
    if r10:
        return r10[0]
    return matches[0] if matches else None


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Merge HMA tiles
# ─────────────────────────────────────────────────────────────────────────────
def merge_hma():
    print('=' * 60)
    print('STEP 1: Merging HMA tiles')
    print('=' * 60)
    for t in HMA_TILES:
        print(f'  {t.name}')

    srcs = [rasterio.open(str(t)) for t in HMA_TILES]
    mosaic, out_transform = merge(srcs, method='first')
    profile  = srcs[0].profile.copy()
    nodata   = srcs[0].nodata
    hma_crs  = srcs[0].crs
    for s in srcs:
        s.close()

    arr = mosaic[0].astype('float32')
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)

    h, w = arr.shape
    profile.update(
        height=h, width=w, transform=out_transform,
        count=1, dtype='float32', nodata=np.nan,
        compress='deflate', predictor=3,
        tiled=True, blockxsize=256, blockysize=256,
        BIGTIFF='IF_SAFER',
    )

    out_path = OUT_DIR / 'Merged_HMA.tif'
    with rasterio.open(str(out_path), 'w', **profile) as dst:
        dst.write(arr, 1)

    vm = np.isfinite(arr)
    print(f'\n  Shape            : {arr.shape}')
    print(f'  Valid pixels     : {vm.sum():,}  ({vm.mean():.2%})')
    print(f'  Void pixels      : {(~vm).sum():,}  ({(~vm).mean():.2%})')
    print(f'  Elevation range  : {arr[vm].min():.1f} - {arr[vm].max():.1f} m')
    print(f'  CRS              : {hma_crs}')

    wgs84 = transform_bounds(hma_crs, 'EPSG:4326',
                              *[getattr(rasterio.open(str(out_path)).bounds, k)
                                for k in ('left','bottom','right','top')])
    print(f'  WGS84 extent: N={wgs84[3]:.4f} S={wgs84[1]:.4f} '
          f'W={wgs84[0]:.4f} E={wgs84[2]:.4f}')
    print(f'  Saved -> {out_path.name}  '
          f'({out_path.stat().st_size / 1_048_576:.1f} MB)')

    return out_path, profile, hma_crs, out_transform, (h, w)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Mosaic + clip each Sentinel band to HMA grid
# ─────────────────────────────────────────────────────────────────────────────
def process_band(band_suffix, out_name, hma_profile,
                  hma_crs, hma_transform, hma_shape):
    print(f'\n  {band_suffix}  ->  {out_name}')

    sources = []
    for safe in SAFE_DIRS:
        p = find_band(safe, band_suffix)
        if p and p.exists():
            sources.append(p)
            print(f'    + {p.name}')
        else:
            print(f'    - not found in {safe.name[:40]}')

    if not sources:
        raise FileNotFoundError(
            f'No source files found for {band_suffix}. '
            f'Check SAFE_DIRS in the script.')

    # Mosaic all tiles for this band
    srcs = [rasterio.open(str(p)) for p in sources]
    mosaic, mosaic_transform = merge(srcs, method='first')
    sentinel_crs = srcs[0].crs
    for s in srcs:
        s.close()

    mosaic_arr = mosaic[0].astype('float32')
    # JP2 files often use 0 as nodata — replace with NaN
    mosaic_arr = np.where((mosaic_arr == 0) | ~np.isfinite(mosaic_arr),
                           np.nan, mosaic_arr)

    # Reproject mosaic onto the HMA 8m pixel grid
    clipped = np.full(hma_shape, np.nan, dtype='float32')

    mosaic_profile = {
        'driver': 'GTiff', 'dtype': 'float32', 'count': 1,
        'height': mosaic_arr.shape[0], 'width': mosaic_arr.shape[1],
        'transform': mosaic_transform, 'crs': sentinel_crs,
        'nodata': np.nan,
    }

    with rasterio.io.MemoryFile() as mf:
        with mf.open(**mosaic_profile) as tmp:
            tmp.write(mosaic_arr, 1)
        with mf.open() as tmp:
            reproject(
                rasterio.band(tmp, 1),
                clipped,
                src_transform=mosaic_transform,
                src_crs=sentinel_crs,
                dst_transform=hma_transform,
                dst_crs=hma_crs,
                resampling=Resampling.cubic,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )

    # Fill edge NaNs (reprojection boundary artefacts)
    clipped = nn_fill(clipped)

    valid_pct = np.isfinite(clipped).mean() * 100
    print(f'    Reprojected shape: {clipped.shape}  '
          f'valid={valid_pct:.1f}%')

    if valid_pct < 30:
        print(f'    WARNING: Only {valid_pct:.1f}% valid pixels! '
              f'Sentinel tiles may not fully cover the HMA extent.')

    out_path = OUT_DIR / out_name
    save_tif(out_path, clipped, hma_profile)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print('\n' + '=' * 60)
    print('  prepare_nepal_inputs.py')
    print('  Nepal study area — input preparation')
    print('=' * 60 + '\n')

    if not HMA_TILES:
        raise FileNotFoundError(f'No HMA .tif files in {NEPAL}')
    print(f'HMA tiles: {len(HMA_TILES)}')
    for t in HMA_TILES:
        print(f'  {t.name}')

    print(f'\nSentinel SAFE folders (L2A): {len(SAFE_DIRS)}')
    for s in SAFE_DIRS:
        print(f'  {"OK" if s.exists() else "MISSING"}  {s.name[:55]}')

    # STEP 1 — merge HMA
    hma_out, hma_profile, hma_crs, hma_transform, hma_shape = merge_hma()

    # STEP 2 — Sentinel bands
    print('\n' + '=' * 60)
    print('STEP 2: Processing Sentinel-2 bands')
    print('=' * 60)

    sentinel_outs = []
    for band_suffix, out_name in BANDS:
        try:
            p = process_band(band_suffix, out_name,
                              hma_profile, hma_crs, hma_transform, hma_shape)
            sentinel_outs.append(p)
        except Exception as e:
            print(f'  ERROR: {e}')

    # Summary
    print('\n' + '=' * 60)
    print('DONE — Files in Nepal/input/:')
    print('=' * 60)
    for p in [hma_out] + sentinel_outs:
        if p.exists():
            print(f'  OK  {p.name:<30} '
                  f'({p.stat().st_size / 1_048_576:.1f} MB)')

    print("""
In Advanced_FeatureFused_DEM_VoidFilling.ipynb
update the path cell to:

    BASE       = Path('/content/drive/MyDrive/Nepal/input')
    HMA_PATH   = BASE / 'Merged_HMA.tif'
    COP_PATH   = BASE / 'Copernicus_GLO30_Nepal.tif'
    S2_B4_PATH = BASE / 'S2_B4_Red.tif'
    S2_B3_PATH = BASE / 'S2_B3_Green.tif'
    S2_B2_PATH = BASE / 'S2_B2_Blue.tif'
    S2_B8_PATH = BASE / 'S2_B8_NIR.tif'
    OUT_DIR    = BASE / 'outputs'
""")


if __name__ == '__main__':
    main()
