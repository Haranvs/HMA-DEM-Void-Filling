"""
clip_sentinel_bands.py
======================
Mosaics the two Sentinel-2 tiles (T43SFR + T43SGR) for each band (B02, B03,
B04, B08), clips them to your Area-of-Interest polygon, and saves four
ready-to-use GeoTIFFs.

OUTPUT FILES  (written to  /Users/haranvs/Downloads/IITJ/area/)
  S2_B2_Blue.tif
  S2_B3_Green.tif
  S2_B4_Red.tif
  S2_B8_NIR.tif

HOW TO RUN
----------
  cd /Users/haranvs/Downloads/IITJ
  source venv/bin/activate
  pip install rasterio fiona shapely numpy
  python clip_sentinel_bands.py
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.warp import reproject, Resampling
import fiona
from shapely.geometry import shape, mapping
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  —  edit only if your folder structure is different
# ─────────────────────────────────────────────────────────────────────────────
BASE   = Path('/Users/haranvs/Downloads/IITJ')
ZONE   = BASE / 'ZONE'

# The two .SAFE folders you downloaded
SAFE_SFR = ZONE / 'S2B_MSIL2A_20260518T052639_N0512_R105_T43SFR_20260518T091257.SAFE'
SAFE_SGR = ZONE / 'S2B_MSIL2A_20260518T052639_N0512_R105_T43SGR_20260518T091257.SAFE'

# Area-of-interest shapefile / GeoPackage / GeoJSON
# The polygon layer you called "Area" in QGIS
AOI_PATH = BASE / 'area' / 'Area.shp'   # ← change extension if .gpkg or .geojson

# Output directory (same as your HMA / Copernicus files)
OUT_DIR  = BASE / 'area'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Band definitions:  (output_name,  band_filename_suffix)
BANDS = [
    ('S2_B2_Blue.tif',  'B02_10m.jp2'),
    ('S2_B3_Green.tif', 'B03_10m.jp2'),
    ('S2_B4_Red.tif',   'B04_10m.jp2'),
    ('S2_B8_NIR.tif',   'B08_10m.jp2'),
]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def find_band(safe_dir: Path, suffix: str) -> Path:
    """Locate a band file inside a .SAFE folder by suffix match."""
    matches = list(safe_dir.rglob(f'*{suffix}'))
    # Prefer R10m folder
    r10 = [p for p in matches if 'R10m' in str(p)]
    if r10:
        return r10[0]
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find *{suffix} inside {safe_dir}\n"
        f"  Searched: {safe_dir}"
    )


def load_aoi_geometry(aoi_path: Path):
    """Return list of geometry dicts (in source CRS) + the CRS string."""
    with fiona.open(str(aoi_path)) as src:
        crs_wkt = src.crs_wkt
        geoms   = [feature['geometry'] for feature in src]
    print(f"  AOI file    : {aoi_path.name}")
    print(f"  AOI CRS     : {crs_wkt[:80]} …")
    print(f"  Features    : {len(geoms)}")
    return geoms, crs_wkt


def reproject_geoms_to_raster_crs(geoms, geom_crs_wkt, raster_crs):
    """Reproject AOI geometries to the raster CRS for masking."""
    from pyproj import Transformer
    from shapely.ops import transform as shp_transform
    import pyproj

    geom_crs    = pyproj.CRS(geom_crs_wkt)
    target_crs  = pyproj.CRS(raster_crs)

    if geom_crs == target_crs:
        return geoms   # already matching

    transformer = Transformer.from_crs(geom_crs, target_crs,
                                       always_xy=True)

    def _transform(x, y, z=None):
        return transformer.transform(x, y)

    reprojected = []
    for g in geoms:
        shp = shape(g)
        shp_reproj = shp_transform(_transform, shp)
        reprojected.append(mapping(shp_reproj))
    return reprojected


def process_band(out_name: str, band_suffix: str,
                 aoi_geoms, aoi_crs_wkt: str) -> None:
    """Mosaic two tiles, clip to AOI, save as GeoTIFF."""
    print(f"\n{'='*60}")
    print(f"Processing  {out_name}  ({band_suffix})")
    print(f"{'='*60}")

    # ── locate source files ───────────────────────────────────────────────
    path_sfr = find_band(SAFE_SFR, band_suffix)
    path_sgr = find_band(SAFE_SGR, band_suffix)
    print(f"  Tile SFR  : {path_sfr.name}")
    print(f"  Tile SGR  : {path_sgr.name}")

    # ── mosaic ────────────────────────────────────────────────────────────
    print("  Mosaicking …")
    src_sfr = rasterio.open(str(path_sfr))
    src_sgr = rasterio.open(str(path_sgr))
    mosaic, mosaic_transform = merge([src_sfr, src_sgr])
    mosaic_profile = src_sfr.profile.copy()
    mosaic_profile.update({
        'height'   : mosaic.shape[1],
        'width'    : mosaic.shape[2],
        'transform': mosaic_transform,
        'driver'   : 'GTiff',
        'compress' : 'deflate',
        'dtype'    : 'float32',
    })
    raster_crs = src_sfr.crs
    src_sfr.close()
    src_sgr.close()
    print(f"  Mosaic shape : {mosaic.shape}  CRS: {raster_crs}")

    # ── reproject AOI to raster CRS ───────────────────────────────────────
    geoms_reproj = reproject_geoms_to_raster_crs(
        aoi_geoms, aoi_crs_wkt, raster_crs
    )

    # ── clip (mask) to AOI ────────────────────────────────────────────────
    print("  Clipping to AOI …")
    from rasterio.io import MemoryFile
    with MemoryFile() as memfile:
        with memfile.open(**mosaic_profile) as tmp:
            tmp.write(mosaic.astype('float32'))
        with memfile.open() as tmp:
            clipped, clip_transform = mask(
                tmp,
                geoms_reproj,
                crop=True,
                nodata=np.nan,
                filled=True,
            )
            clip_profile = tmp.profile.copy()

    clipped = clipped[0].astype('float32')   # squeeze band dim

    # Replace 0-nodata from JP2 with NaN
    clipped = np.where(clipped == 0, np.nan, clipped)

    # Replace any negative values (rare edge artefact) with NaN
    clipped = np.where(clipped < 0, np.nan, clipped)

    valid_pct = np.isfinite(clipped).mean() * 100
    print(f"  Clipped shape: {clipped.shape}  valid: {valid_pct:.1f}%")
    if valid_pct < 10:
        print("  WARNING: very few valid pixels — check that AOI overlaps the tiles!")

    # ── save ──────────────────────────────────────────────────────────────
    out_path = OUT_DIR / out_name
    clip_profile.update({
        'driver'   : 'GTiff',
        'dtype'    : 'float32',
        'count'    : 1,
        'height'   : clipped.shape[0],
        'width'    : clipped.shape[1],
        'transform': clip_transform,
        'nodata'   : float('nan'),
        'compress' : 'deflate',
        'predictor': 3,
        'tiled'    : True,
        'blockxsize': 256,
        'blockysize': 256,
        'BIGTIFF'  : 'IF_SAFER',
    })
    with rasterio.open(str(out_path), 'w', **clip_profile) as dst:
        dst.write(clipped, 1)

    size_mb = out_path.stat().st_size / 1_048_576
    print(f"  ✓  Saved → {out_path.name}  ({size_mb:.1f} MB)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  clip_sentinel_bands.py")
    print("  Mosaic + Clip Sentinel-2 bands to Area of Interest")
    print("="*60 + "\n")

    # ── verify SAFE folders exist ─────────────────────────────────────────
    for p in [SAFE_SFR, SAFE_SGR]:
        if not p.exists():
            raise FileNotFoundError(f"SAFE folder not found: {p}")
        print(f"  ✓  Found SAFE: {p.name}")

    # ── load AOI ──────────────────────────────────────────────────────────
    # Try common extensions if exact path not found
    aoi_path = AOI_PATH
    if not aoi_path.exists():
        for ext in ['.shp', '.gpkg', '.geojson', '.json']:
            candidate = AOI_PATH.with_suffix(ext)
            if candidate.exists():
                aoi_path = candidate
                break
        if not aoi_path.exists():
            # Last resort: search for any shapefile in the area folder
            candidates = list(OUT_DIR.glob('*.shp')) + \
                         list(OUT_DIR.glob('*.gpkg')) + \
                         list(OUT_DIR.glob('*.geojson')) + \
                         list((BASE / 'area').glob('*.shp'))
            if candidates:
                aoi_path = candidates[0]
                print(f"  Auto-detected AOI: {aoi_path}")
            else:
                raise FileNotFoundError(
                    f"AOI file not found at {AOI_PATH}\n"
                    f"Edit AOI_PATH at the top of this script to point to your "
                    f"area shapefile/GeoPackage/GeoJSON."
                )

    aoi_geoms, aoi_crs_wkt = load_aoi_geometry(aoi_path)

    # ── process each band ─────────────────────────────────────────────────
    for out_name, band_suffix in BANDS:
        process_band(out_name, band_suffix, aoi_geoms, aoi_crs_wkt)

    # ── summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ALL DONE — output files:")
    for out_name, _ in BANDS:
        p = OUT_DIR / out_name
        if p.exists():
            print(f"  {p}")
    print("\nUpload these to Google Drive  MyDrive/area/  and you're ready")
    print("to run the Advanced_FeatureFused_DEM_VoidFilling notebook.")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
