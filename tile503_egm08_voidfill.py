#!/usr/bin/env python3
"""
HMA Tile-503 Void Fill — EGM2008-unified datum pipeline
=========================================================
Tile-503: 12500x12500, 8m Albers, Manali/Lahaul-Spiti region
  WGS84 bbox: W=76.84 S=31.68 E=77.99 N=32.64

DATUM STRATEGY (fixes the old ellipsoidal/orthometric mismatch):
  - HMA DEM      : ellipsoidal  → convert to EGM2008 orthometric
  - ICeSat-2 ATL06: ellipsoidal → convert to EGM2008 orthometric
  - Copernicus    : EGM2008     → no change needed
  - ALOS AW3D30  : EGM96       → convert EGM96 -> EGM2008

OUTPUTS (all EGM2008 orthometric, 8m Albers):
  tile503_HMA_EGM08.tif          HMA with voids, EGM2008
  tile503_DSF_COP_EGM08.tif      Delta Surface Fill, Copernicus ref
  tile503_DSF_ALOS_EGM08.tif     Delta Surface Fill, ALOS ref
  tile503_GBM_COP_EGM08.tif      GBM, Copernicus ref
  tile503_GBM_ALOS_EGM08.tif     GBM, ALOS ref
  tile503_CRPAG_COP_EGM08.tif    (placed here by Colab CRPAG script)
  tile503_CRPAG_ALOS_EGM08.tif   (placed here by Colab CRPAG script)

USAGE (CMD):
  cd C:/path/to/script
  set EARTHDATA_USERNAME=haranvs
  set EARTHDATA_PASSWORD=your_password
  set OPENTOPO_KEY=df54f0105307e5912413b484f7099780
  set PYTHONIOENCODING=utf-8
  "...venv/Scripts/python.exe" tile503_egm08_voidfill.py
"""
from __future__ import annotations
import os, sys, gc, time, json, warnings
from pathlib import Path
import numpy as np
import requests

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE     = Path(__file__).resolve().parent
OUT_DIR  = BASE / 'IITJ_tile503_EGM08'
ICE_DIR  = OUT_DIR / 'icesat2_503'
S2_DIR   = OUT_DIR / 'sentinel2_503'
OUT_DIR.mkdir(exist_ok=True)
ICE_DIR.mkdir(exist_ok=True)
S2_DIR.mkdir(exist_ok=True)

# Input files (auto-detected from common locations)
def _find(candidates):
    for p in candidates:
        if Path(p).exists(): return Path(p)
    return None

HMA_RAW = _find([
    BASE / 'HMA_DEM8m_MOS_20170716_tile-503.tif',
    BASE / 'IITJ_VoidFill_Windows/IITJ_VoidFill_Windows/data/HMA/HMA_DEM8m_MOS_20170716_tile-503.tif',
])
COP_RAW = _find([
    BASE / 'IITJ_VoidFill_Windows/IITJ_VoidFill_Windows/data/HMA/Copernicus_GLO30_tile503.tif',
    BASE / 'Copernicus_GLO30_tile503.tif',
])

ALOS_RAW_TIF = OUT_DIR / 'tile503_ALOS_raw.tif'
ALOS_EGM08   = OUT_DIR / 'tile503_ALOS_EGM08.tif'
COP_ALIGNED  = OUT_DIR / 'tile503_COP_aligned.tif'
HMA_EGM08    = OUT_DIR / 'tile503_HMA_EGM08.tif'

DSF_COP      = OUT_DIR / 'tile503_DSF_COP_EGM08.tif'
DSF_ALOS     = OUT_DIR / 'tile503_DSF_ALOS_EGM08.tif'
GBM_COP      = OUT_DIR / 'tile503_GBM_COP_EGM08.tif'
GBM_ALOS     = OUT_DIR / 'tile503_GBM_ALOS_EGM08.tif'
CRPAG_COP    = OUT_DIR / 'tile503_CRPAG_COP_EGM08.tif'
CRPAG_ALOS   = OUT_DIR / 'tile503_CRPAG_ALOS_EGM08.tif'

OPENTOPO_KEY = os.environ.get('OPENTOPO_KEY', 'df54f0105307e5912413b484f7099780')

# ── Core imports ───────────────────────────────────────────────────────────────
import rasterio
from rasterio.warp import reproject as rio_reproject, transform as rio_transform
from rasterio.warp import transform_bounds
from rasterio.enums import Resampling
from rasterio.transform import rowcol as rio_rowcol
from rasterio.crs import CRS as RioCRS
from scipy.ndimage import gaussian_filter, distance_transform_edt, uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor
import h5py
import pyproj
from pyproj import Transformer

# Enable PROJ network for on-the-fly geoid grid download
try:
    pyproj.network.set_network_enabled(True)
    _NET = True
except Exception:
    _NET = False

_GLOBAL_T_ELLIPS_EGM08 = None   # set in main() before EGM96 two-step path is used

# ICeSat-2 quality thresholds
MSRM_MIN = 8      # minimum n_fit_photons per segment


# ══════════════════════════════════════════════════════════════════════════════
# EGM2008 CONVERSION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _make_ellips_to_egm08_transformer():
    """WGS84 ellipsoidal height -> EGM2008 orthometric height."""
    try:
        t = Transformer.from_crs("EPSG:4979", "EPSG:9518", always_xy=True)
        # Quick test
        _, _, h = t.transform(77.0, 32.0, 0.0)
        if abs(h) < 200:     # undulation should be ~30-50m in this region
            return t
    except Exception:
        pass
    # Fallback pipeline (explicit grid name)
    try:
        t = Transformer.from_pipeline(
            "+proj=pipeline "
            "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
            "+step +proj=vgridshift +grids=us_nga_egm2008_1.tif +multiplier=-1 "
            "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
        )
        return t
    except Exception:
        raise RuntimeError(
            "Cannot build EGM2008 transformer. "
            "Ensure pyproj >= 3.3 and internet access (cdn.proj.org) OR "
            "install proj-data: conda install -c conda-forge proj-data"
        )


def _make_egm96_to_egm08_transformer():
    """
    EGM96 orthometric height -> EGM2008 orthometric height.
    Strategy: EPSG:9707 (WGS84 + EGM96) -> EPSG:9518 (WGS84 + EGM2008).
    PROJ downloads grids from cdn.proj.org on first use.
    Input/output: (lon, lat, H)  with always_xy=True
    """
    # Approach 1: EPSG compound CRS — cleanest, lets PROJ find the right grids
    try:
        t = Transformer.from_crs("EPSG:9707", "EPSG:9518", always_xy=True)
        # Quick sanity check — undulation difference EGM96→EGM2008 in Manali ~0-2m
        lon_t, lat_t, h_in = 77.0, 32.0, 1000.0
        _, _, h_out = t.transform(lon_t, lat_t, h_in)
        diff = abs(h_out - h_in)
        if diff < 10:   # reasonable EGM96-EGM2008 difference
            print(f'    EGM96->EGM2008 transformer ready (test diff={h_out-h_in:+.3f}m at Manali)')
            return t
    except Exception as e1:
        pass

    # Approach 2: explicit pipeline with PROJ network grid names
    for grid_egm96, grid_egm08 in [
        ('us_nga_egm96_15.tif',   'us_nga_egm2008_1.tif'),
        ('egm96_15.gtx',           'egm08_25.gtx'),
    ]:
        try:
            t = Transformer.from_pipeline(
                f"+proj=pipeline "
                f"+step +proj=unitconvert +xy_in=deg +xy_out=rad "
                f"+step +proj=vgridshift +grids={grid_egm96} +multiplier=1 "
                f"+step +proj=vgridshift +grids={grid_egm08} +multiplier=-1 "
                f"+step +proj=unitconvert +xy_in=rad +xy_out=deg"
            )
            return t
        except Exception:
            continue

    # Approach 3: two-step via ellipsoidal using the EGM2008 transformer.
    # H_EGM2008 = H_EGM96 + (N_EGM96 - N_EGM2008)
    # We compute N_EGM96 by going: EGM96 -> ellipsoidal (via EPSG:9707->4979)
    # then EGM2008 = ellipsoidal - N_EGM2008 (via existing t_ellips_egm08).
    # This is done in-place in convert_raster_to_egm08() when src_datum='egm96'.
    print('    WARNING: Cannot build EGM96->EGM2008 direct transformer.')
    print('    Using two-step method: EGM96->ellipsoidal->EGM2008 (requires EGM2008 grid only).')
    try:
        t_egm96_to_ell = Transformer.from_crs("EPSG:9707", "EPSG:4979", always_xy=True)
        return ('twostep', t_egm96_to_ell)
    except Exception:
        raise RuntimeError(
            "All EGM96->EGM2008 transformer methods failed.\n"
            "Fix: conda install -c conda-forge proj-data   (installs geoid grids)\n"
            "  OR: pip install pygeodesy"
        )


def convert_raster_to_egm08(src_path: Path, dst_path: Path,
                              src_datum: str, transformer: Transformer,
                              geo_crs=None):
    """
    Convert a raster's vertical datum to EGM2008.
    src_datum: 'ellipsoidal' | 'egm96' | 'egm2008'
    transformer: pyproj Transformer built for (lon, lat, h_src) -> (lon, lat, H_egm08)
    """
    if src_datum == 'egm2008':
        import shutil; shutil.copy2(str(src_path), str(dst_path))
        print(f'    Already EGM2008, copied: {dst_path.name}')
        return

    if dst_path.exists():
        print(f'    Already exists: {dst_path.name}')
        return

    print(f'    Converting {src_path.name} ({src_datum} -> EGM2008)...')
    t0 = time.time()

    with rasterio.open(str(src_path)) as src:
        data  = src.read(1).astype('float64')
        meta  = src.meta.copy()
        nd    = src.nodata if src.nodata is not None else -9999.0
        crs   = src.crs
        tf    = src.transform
        H, W  = src.height, src.width

    valid = (data != nd) & np.isfinite(data)

    if geo_crs is None:
        geo_crs = pyproj.CRS.from_epsg(4326)

    # Build lon/lat grids for all pixels
    rows_idx, cols_idx = np.where(valid)
    if rows_idx.size == 0:
        print('    WARNING: No valid pixels found')
        return

    # Chunk to avoid memory explosion on 12500x12500
    chunk = 500_000
    h_out = data.copy()

    proj_to_geo = Transformer.from_crs(crs.to_epsg() or crs.to_wkt(),
                                        geo_crs, always_xy=True)

    for i in range(0, len(rows_idx), chunk):
        r = rows_idx[i:i+chunk]
        c = cols_idx[i:i+chunk]
        # Pixel centre coordinates in source CRS
        xs = tf.c + (c + 0.5) * tf.a
        ys = tf.f + (r + 0.5) * tf.e
        # To geographic (lon, lat)
        lons, lats = proj_to_geo.transform(xs, ys)
        h_src = data[r, c]
        # Apply vertical datum shift
        if isinstance(transformer, tuple) and transformer[0] == 'twostep':
            # Two-step: EGM96 -> ellipsoidal -> EGM2008
            t_egm96_ell = transformer[1]
            _, _, h_ell = t_egm96_ell.transform(lons, lats, h_src)
            _, _, h_egm08 = _GLOBAL_T_ELLIPS_EGM08.transform(lons, lats, h_ell)
        else:
            _, _, h_egm08 = transformer.transform(lons, lats, h_src)
        h_out[r, c] = h_egm08

    h_out = h_out.astype('float32')
    h_out[~valid] = nd

    meta.update(dtype='float32', nodata=nd, compress='deflate',
                tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(str(dst_path), 'w', **meta) as dst:
        dst.write(h_out, 1)

    print(f'    Saved: {dst_path.name}  ({dst_path.stat().st_size/1e6:.0f} MB, '
          f'{time.time()-t0:.0f}s)')


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def fill_nan_nearest(a):
    a = np.asarray(a, 'float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def load_aligned(src_path: Path, ref_transform, ref_crs, H: int, W: int,
                 res=Resampling.bilinear, nodata=None) -> np.ndarray:
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(str(src_path)) as s:
        nd = nodata if nodata is not None else (s.nodata or -9999.0)
        rio_reproject(
            rasterio.band(s, 1), out,
            src_transform=s.transform, src_crs=s.crs,
            dst_transform=ref_transform, dst_crs=ref_crs,
            resampling=res,
        )
    out[out == nd] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def save_tif(arr: np.ndarray, path: Path, ref_transform, ref_crs,
             nodata=-9999.0):
    a = np.where(np.isfinite(arr), arr, nodata).astype('float32')
    with rasterio.open(str(path), 'w', driver='GTiff',
                       height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype='float32',
                       crs=ref_crs, transform=ref_transform,
                       nodata=nodata, compress='deflate',
                       tiled=True, blockxsize=512, blockysize=512) as dst:
        dst.write(a, 1)


def get_ref_meta(tif_path: Path):
    with rasterio.open(str(tif_path)) as s:
        return s.transform, s.crs, s.height, s.width, s.nodata


def slope_aspect(dem: np.ndarray, res_m=8.0):
    dx = np.gradient(dem, axis=1) / res_m
    dy = np.gradient(dem, axis=0) / res_m
    slope  = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))
    aspect = np.degrees(np.arctan2(-dx, dy)) % 360
    return slope.astype('float32'), aspect.astype('float32')


def curvature(dem: np.ndarray, res_m=8.0):
    lap = (
        np.gradient(np.gradient(dem, axis=0), axis=0) +
        np.gradient(np.gradient(dem, axis=1), axis=1)
    ) / (res_m ** 2)
    return lap.astype('float32')


def tpi(dem: np.ndarray, radius_px: int) -> np.ndarray:
    return (dem - uniform_filter(dem, size=2*radius_px+1)).astype('float32')


def tri(dem: np.ndarray) -> np.ndarray:
    from scipy.ndimage import generic_filter
    def _tri(patch): return np.sum(np.abs(patch - patch[4]))
    return generic_filter(dem, _tri, size=3).astype('float32')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0-A: Download ALOS AW3D30
# ══════════════════════════════════════════════════════════════════════════════
def download_alos(bbox):
    if ALOS_RAW_TIF.exists():
        print(f'  ALOS raw already present: {ALOS_RAW_TIF.name}')
        return
    west, south, east, north = bbox
    url = (
        f'https://portal.opentopography.org/API/globaldem?demtype=AW3D30'
        f'&south={south}&north={north}&west={west}&east={east}'
        f'&outputFormat=GTiff&API_Key={OPENTOPO_KEY}'
    )
    print('  Downloading ALOS AW3D30...')
    r = requests.get(url, stream=True, timeout=300)
    r.raise_for_status()
    total = 0
    with open(str(ALOS_RAW_TIF), 'wb') as f:
        for chunk in r.iter_content(65536):
            f.write(chunk); total += len(chunk)
            print(f'\r    {total/1e6:.1f} MB downloaded', end='', flush=True)
    print(f'\n  Raw ALOS: {ALOS_RAW_TIF.name} ({ALOS_RAW_TIF.stat().st_size/1e6:.1f} MB)')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0-B: Download Sentinel-2 (for GBM features)
# ══════════════════════════════════════════════════════════════════════════════
def download_sentinel2(bbox):
    needed = {'B03':'S2_B03.tif','B04':'S2_B04.tif','B08':'S2_B08.tif',
              'B11':'S2_B11.tif','B12':'S2_B12.tif'}
    missing = {k: v for k, v in needed.items() if not (S2_DIR / v).exists()}
    if not missing:
        print(f'  Sentinel-2: all bands present in {S2_DIR.name}/')
        return

    try:
        import pystac_client, planetary_computer
    except ImportError:
        print('  WARNING: pystac_client/planetary_computer not installed - GBM will use terrain features only')
        return

    wmin, smin, emax, nmax = bbox
    catalog = pystac_client.Client.open(
        'https://planetarycomputer.microsoft.com/api/stac/v1',
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=['sentinel-2-l2a'],
        bbox=[wmin, smin, emax, nmax],
        datetime='2020-01-01/2023-12-31',
        query={'eo:cloud_cover': {'lt': 30}},
        max_items=50,
    )
    items = list(search.items())
    if not items:
        print('  WARNING: No Sentinel-2 scenes found')
        return

    def score(item):
        cc = item.properties.get('eo:cloud_cover', 100)
        m  = int(item.datetime.strftime('%m'))
        return cc * (1 if 5 <= m <= 10 else 3)

    items.sort(key=score)
    best = items[0]
    print(f'  Best S2 scene: {best.id[:40]}  cloud={best.properties.get("eo:cloud_cover","?")}%')

    for band_key, fname in missing.items():
        out_path = S2_DIR / fname
        asset_key = {'B03':'B03','B04':'B04','B08':'B08','B11':'B11','B12':'B12'}[band_key]
        if asset_key not in best.assets:
            print(f'  WARNING: {asset_key} not in scene assets')
            continue
        href = best.assets[asset_key].href
        print(f'  Downloading {band_key}...')
        import numpy as np_ ; from rasterio.windows import Window
        for attempt in range(3):
            try:
                with rasterio.open(href) as src:
                    meta = src.meta.copy()
                    meta.update(driver='GTiff', compress='deflate',
                                tiled=True, blockxsize=512, blockysize=512)
                    h, w = src.height, src.width
                    data = np_.zeros((h, w), dtype=src.dtypes[0])
                    bs = 1024
                    for ro in range(0, h, bs):
                        for co in range(0, w, bs):
                            win = Window(co, ro, min(bs, w-co), min(bs, h-ro))
                            try:
                                data[ro:ro+win.height, co:co+win.width] = src.read(1, window=win)
                            except Exception:
                                pass
                    with rasterio.open(str(out_path), 'w', **meta) as dst:
                        dst.write(data, 1)
                print(f'    Saved: {fname} ({out_path.stat().st_size/1e6:.0f} MB)')
                break
            except Exception as e:
                print(f'    Attempt {attempt+1} failed: {e}')
                if attempt < 2: time.sleep(5)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 0-C: Download ICeSat-2 ATL06
# ══════════════════════════════════════════════════════════════════════════════
def _has_points_in_bbox(h5_path: Path, bbox) -> bool:
    """Quick check: does this ATL06 file have any data within bbox?"""
    wmin, smin, emax, nmax = bbox
    try:
        with h5py.File(str(h5_path), 'r') as f:
            for beam in BEAMS:
                if beam not in f or 'land_ice_segments' not in f[beam]:
                    continue
                lon = f[beam]['land_ice_segments']['longitude'][:]
                lat = f[beam]['land_ice_segments']['latitude'][:]
                h = f[beam]['land_ice_segments']['h_li'][:]
                if np.any((lon >= wmin) & (lon <= emax) & (lat >= smin) & (lat <= nmax)
                          & (h > -500) & (h < 9000)):
                    return True
    except Exception:
        pass
    return False


def download_icesat2(bbox):
    # Check files already downloaded for this tile
    existing = list(ICE_DIR.glob('ATL06*.h5'))
    if existing:
        # Verify at least one file covers the bbox
        covering = [f for f in existing if _has_points_in_bbox(f, bbox)]
        if covering:
            print(f'  ICeSat-2: {len(existing)} file(s) in {ICE_DIR.name}/ '
                  f'({len(covering)} cover tile-503 bbox)')
            return True
        else:
            print(f'  ICeSat-2: {len(existing)} file(s) in {ICE_DIR.name}/ but NONE cover tile-503 bbox.')
            print('  Clearing and re-downloading for correct bbox...')
            for f in existing:
                f.unlink()

    # Legacy folder check — only use if files actually cover our bbox
    legacy_dir = BASE / 'IITJ_VoidFill_Windows' / 'IITJ_VoidFill_Windows' / 'data' / 'icesat2'
    if legacy_dir.exists():
        leg = list(legacy_dir.glob('ATL06*.h5'))
        covering = [f for f in leg if _has_points_in_bbox(f, bbox)]
        if covering:
            import shutil
            print(f'  ICeSat-2: {len(covering)}/{len(leg)} legacy files cover tile-503 bbox, copying...')
            for f in covering:
                dst = ICE_DIR / f.name
                if not dst.exists():
                    shutil.copy2(str(f), str(dst))
            return True
        elif leg:
            print(f'  ICeSat-2: {len(leg)} legacy files found but none cover tile-503 bbox — downloading fresh.')

    try:
        import earthaccess
    except ImportError:
        print('  ERROR: earthaccess not installed (pip install earthaccess)')
        return False

    uname = os.environ.get('EARTHDATA_USERNAME')
    pword = os.environ.get('EARTHDATA_PASSWORD')
    print('  Logging in to NASA Earthdata...')
    try:
        auth = earthaccess.login(strategy='environment' if (uname and pword) else 'interactive')
        if not auth.authenticated:
            print('  ERROR: Earthdata authentication failed.')
            return False
    except Exception as e:
        print(f'  ERROR: {e}'); return False

    wmin, smin, emax, nmax = bbox
    print(f'  Searching ATL06 for tile-503 bbox ({wmin:.2f},{smin:.2f},{emax:.2f},{nmax:.2f})...')
    results = earthaccess.search_data(
        short_name='ATL06', version='006',
        bounding_box=(wmin, smin, emax, nmax),
        temporal=('2019-01-01', '2024-12-31'),
        count=200,
    )
    if not results:
        print('  No ATL06 granules found.')
        return False

    print(f'  Found {len(results)} granule(s). Downloading...')
    earthaccess.download(results, local_path=str(ICE_DIR))
    return True


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Extract & convert ICeSat-2 to EGM2008
# ══════════════════════════════════════════════════════════════════════════════
BEAMS = ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']

def extract_icesat2_egm08(bbox, t_ellips_egm08: Transformer):
    h5_files = sorted(ICE_DIR.glob('ATL06*.h5'))
    if not h5_files:
        print('  ERROR: No ATL06 files found'); sys.exit(1)

    wmin, smin, emax, nmax = bbox
    lons, lats, hs = [], [], []

    for fpath in h5_files:
        try:
            with h5py.File(str(fpath), 'r') as f:
                for beam in BEAMS:
                    if beam not in f or 'land_ice_segments' not in f[beam]: continue
                    lis   = f[beam]['land_ice_segments']
                    lon   = lis['longitude'][:]
                    lat   = lis['latitude'][:]
                    h     = lis['h_li'][:]
                    sigma = lis['h_li_sigma'][:]
                    qsum  = lis['atl06_quality_summary'][:]
                    geo   = lis['geophysical']
                    fit   = lis['fit_statistics']

                    mask = ((lon >= wmin) & (lon <= emax) &
                            (lat >= smin) & (lat <= nmax) &
                            (h > -500) & (h < 9000) &   # exclude HDF5 fill value (3.4e38)
                            (sigma > 0) & (sigma < 20.0) & # valid sigma (fill val = 3.4e38)
                            (qsum == 0))                   # master quality flag covers snow/cloud
                    # Only apply n_fit_photons — bsnow/cloud fill values break those filters
                    if 'n_fit_photons' in fit:
                        mask &= (fit['n_fit_photons'][:] >= MSRM_MIN)

                    if mask.any():
                        lons.append(lon[mask]); lats.append(lat[mask]); hs.append(h[mask])
        except Exception as e:
            print(f'  WARNING: {fpath.name}: {e}')

    if not lons:
        print(f'  ERROR: No valid ATL06 points extracted from {len(h5_files)} file(s).')
        print(f'  Tile-503 bbox: W={wmin:.3f} S={smin:.3f} E={emax:.3f} N={nmax:.3f}')
        print('  Check that icesat2_503/ contains files covering this region.')
        sys.exit(1)

    lons  = np.concatenate(lons)
    lats  = np.concatenate(lats)
    h_ell = np.concatenate(hs)

    print(f'  Extracted {len(h_ell):,} ATL06 points (ellipsoidal)')
    print('  Converting ICeSat-2 ellipsoidal -> EGM2008...')
    _, _, h_egm08 = t_ellips_egm08.transform(lons, lats, h_ell)
    print(f'  Mean undulation applied: {np.mean(h_ell - h_egm08):.2f} m')

    return lons, lats, h_egm08


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: VOID FILL — Delta Surface Fill (DSF)
# ══════════════════════════════════════════════════════════════════════════════
def run_dsf(hma: np.ndarray, ref: np.ndarray, out_path: Path,
            ref_transform, ref_crs, label: str,
            sigma=80.0, iters=3):
    if out_path.exists():
        print(f'  {label}: already exists, skipping.')
        return

    print(f'  {label}: running DSF...')
    t0 = time.time()
    void = ~np.isfinite(hma)
    valid = np.isfinite(hma)

    ref_f = fill_nan_nearest(ref)   # gap-fill reference to avoid NaN propagation

    # Delta = HMA - reference (where HMA is valid)
    delta = np.where(valid, hma - ref_f, np.nan).astype('float64')

    # Iterative Gaussian diffusion of delta into voids
    delta_filled = delta.copy()
    for _ in range(iters):
        smoothed  = gaussian_filter(np.where(np.isfinite(delta_filled),
                                             delta_filled, 0.0), sigma)
        weights   = gaussian_filter(np.isfinite(delta_filled).astype('float64'), sigma)
        with np.errstate(invalid='ignore'):
            interp = np.where(weights > 0, smoothed / weights, 0.0)
        delta_filled = np.where(np.isfinite(delta), delta, interp)

    filled = ref_f + delta_filled
    result = np.where(valid, hma, filled).astype('float32')
    save_tif(result, out_path, ref_transform, ref_crs)
    print(f'  {label}: saved {out_path.name} ({out_path.stat().st_size/1e6:.0f} MB, {time.time()-t0:.0f}s)')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: VOID FILL — GBM (Gradient Boosting Machine)
# ══════════════════════════════════════════════════════════════════════════════
def build_features(ref_dem: np.ndarray, lon_grid: np.ndarray,
                   lat_grid: np.ndarray, s2_dir: Path) -> dict:
    """Build terrain + S2 feature dict. All arrays (H, W)."""
    sl, asp = slope_aspect(fill_nan_nearest(ref_dem))
    curv    = curvature(fill_nan_nearest(ref_dem))
    tp11    = tpi(fill_nan_nearest(ref_dem), 11)
    tp51    = tpi(fill_nan_nearest(ref_dem), 51)
    tr5     = tri(fill_nan_nearest(ref_dem))

    feats = dict(elev=ref_dem, slope=sl, asp_cos=np.cos(np.radians(asp)),
                 asp_sin=np.sin(np.radians(asp)), curv=curv,
                 tpi11=tp11, tpi51=tp51, tri=tr5,
                 lon=lon_grid.astype('float32'), lat=lat_grid.astype('float32'))

    # Sentinel-2 bands
    s2_map = {'B03':'S2_B03.tif','B04':'S2_B04.tif','B08':'S2_B08.tif',
              'B11':'S2_B11.tif','B12':'S2_B12.tif'}
    s2_data = {}
    for bk, fn in s2_map.items():
        fp = s2_dir / fn
        if fp.exists():
            with rasterio.open(str(fp)) as src:
                import rasterio.warp as rw
                arr = np.full((ref_dem.shape[0], ref_dem.shape[1]), np.nan, 'float32')
                # We'll load aligned below — placeholder
            s2_data[bk] = fp

    return feats, s2_data


def sample_features_at_points(feats: dict, s2_paths: dict,
                               ref_transform, ref_crs,
                               lons, lats, H, W) -> np.ndarray:
    """Sample feature dict at lon/lat points -> (N, F) matrix."""
    geo_crs = pyproj.CRS.from_epsg(4326)
    proj_to_ref = Transformer.from_crs(geo_crs,
                                        pyproj.CRS.from_wkt(ref_crs.to_wkt()),
                                        always_xy=True)
    xs, ys = proj_to_ref.transform(lons, lats)
    rows, cols = rio_rowcol(ref_transform, xs, ys)
    rows = np.array(rows, dtype=int); cols = np.array(cols, dtype=int)
    inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)

    feat_list = []
    feat_names = []

    # Static feature arrays
    for name, arr in feats.items():
        v = np.full(len(lons), np.nan, 'float32')
        v[inside] = fill_nan_nearest(arr)[rows[inside], cols[inside]]
        feat_list.append(v); feat_names.append(name)

    # S2 bands (load + align on-the-fly to save RAM)
    for bk, fp in s2_paths.items():
        arr = np.full((H, W), np.nan, 'float32')
        with rasterio.open(str(fp)) as src:
            rio_reproject(rasterio.band(src, 1), arr,
                          src_transform=src.transform, src_crs=src.crs,
                          dst_transform=ref_transform, dst_crs=ref_crs,
                          resampling=Resampling.bilinear)
        arr[~np.isfinite(arr)] = np.nan
        v = np.full(len(lons), np.nan, 'float32')
        v[inside] = fill_nan_nearest(arr)[rows[inside], cols[inside]]
        feat_list.append(v); feat_names.append(bk)

    X = np.column_stack(feat_list)
    return X, feat_names, inside


def run_gbm(hma: np.ndarray, ref: np.ndarray,
            out_path: Path, ref_transform, ref_crs,
            lon_grid: np.ndarray, lat_grid: np.ndarray,
            lons_ice, lats_ice, h_ice_egm08,
            s2_dir: Path, label: str, strip_h=200):
    if out_path.exists():
        print(f'  {label}: already exists, skipping.')
        return

    print(f'  {label}: building GBM...')
    t0 = time.time()
    H, W = hma.shape
    void = ~np.isfinite(hma)
    valid = np.isfinite(hma)

    # --- Build features and sample at ICeSat-2 training points ---
    ref_f = fill_nan_nearest(ref)
    feats, s2_paths = build_features(ref_f, lon_grid, lat_grid, s2_dir)

    print(f'    Sampling features at {len(lons_ice):,} ICeSat-2 points...')
    X_train, feat_names, inside = sample_features_at_points(
        feats, s2_paths, ref_transform, ref_crs, lons_ice, lats_ice, H, W)

    # Target: ICeSat-2 EGM2008 elevation
    y_train = h_ice_egm08

    # Keep only valid samples
    ok = inside & np.isfinite(X_train).all(axis=1)
    X_train = X_train[ok]; y_train = y_train[ok]
    print(f'    Training GBM on {len(y_train):,} points, {X_train.shape[1]} features: {feat_names}')

    model = HistGradientBoostingRegressor(
        max_iter=400, max_leaf_nodes=63, learning_rate=0.05,
        min_samples_leaf=20, random_state=42)
    model.fit(X_train, y_train)
    print(f'    GBM trained in {time.time()-t0:.0f}s')

    # --- Strip-by-strip inference in voids ---
    result = hma.copy()
    buf = 10  # buffer rows for continuity

    for row0 in range(0, H, strip_h):
        r1 = min(row0 + strip_h, H)
        rb0 = max(0, row0 - buf); rb1 = min(H, r1 + buf)

        # Sub-arrays for this strip
        strip_feats = {}
        for name, arr in feats.items():
            strip_feats[name] = arr[rb0:rb1]
        strip_lons = lon_grid[rb0:rb1]
        strip_lats = lat_grid[rb0:rb1]

        # S2 for strip
        Hsub = rb1 - rb0
        strip_s2 = {}
        for bk, fp in s2_paths.items():
            from rasterio.windows import Window as W_
            arr_s = np.full((Hsub, W), np.nan, 'float32')
            with rasterio.open(str(fp)) as src:
                # Compute window in S2 space
                import affine
                sub_tf = ref_transform * affine.Affine.translation(0, rb0)
                rio_reproject(rasterio.band(src, 1), arr_s,
                              src_transform=src.transform, src_crs=src.crs,
                              dst_transform=ref_transform * __import__('affine').Affine.translation(0, rb0),
                              dst_crs=ref_crs, resampling=Resampling.bilinear)
            strip_s2[bk] = arr_s

        # Build X for whole strip
        feat_vecs = []
        for name in feat_names:
            if name in strip_feats:
                feat_vecs.append(fill_nan_nearest(strip_feats[name]).ravel())
            elif name in strip_s2:
                feat_vecs.append(fill_nan_nearest(strip_s2[name]).ravel())
            elif name == 'lon':
                feat_vecs.append(strip_lons.ravel())
            elif name == 'lat':
                feat_vecs.append(strip_lats.ravel())

        X_strip = np.column_stack(feat_vecs).astype('float32')
        pred_strip = model.predict(X_strip).reshape(Hsub, W).astype('float32')

        # Only fill voids in the non-buffered rows
        for row_abs in range(row0, r1):
            row_rel = row_abs - rb0
            void_mask = void[row_abs]
            result[row_abs, void_mask] = pred_strip[row_rel, void_mask]

        if row0 % 2500 == 0:
            pct = row0 / H * 100
            print(f'    Inference: {pct:.0f}% ({row0}/{H} rows)', end='\r', flush=True)

        del X_strip, pred_strip
        gc.collect()

    print()
    save_tif(result, out_path, ref_transform, ref_crs)
    print(f'  {label}: saved {out_path.name} ({out_path.stat().st_size/1e6:.0f} MB, {time.time()-t0:.0f}s)')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: VALIDATION vs ICeSat-2 EGM2008
# ══════════════════════════════════════════════════════════════════════════════

def sample_dem_at_points(tif_path: Path, lons, lats) -> np.ndarray:
    geo_crs = pyproj.CRS.from_epsg(4326)
    with rasterio.open(str(tif_path)) as src:
        proj = Transformer.from_crs(geo_crs, src.crs, always_xy=True)
        xs, ys = proj.transform(lons, lats)
        rows, cols = rio_rowcol(src.transform, xs, ys)
        rows = np.array(rows, dtype=int); cols = np.array(cols, dtype=int)
        H, W = src.height, src.width
        inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        nd = src.nodata if src.nodata is not None else -9999.0
        data = src.read(1).astype('float64')

    out = np.full(len(lons), np.nan)
    if inside.any():
        v = data[rows[inside], cols[inside]]
        v[v == nd] = np.nan
        out[inside] = v
    return out


def metrics(dem_h, ref_h, label):
    mask = np.isfinite(dem_h) & np.isfinite(ref_h)
    d  = dem_h[mask] - ref_h[mask]
    n  = mask.sum()
    me   = float(np.mean(d))
    mae  = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d**2)))
    std  = float(np.std(d))
    nmad = float(1.4826 * np.median(np.abs(d - np.median(d))))
    ss_res = np.sum(d**2)
    ss_tot = np.sum((ref_h[mask] - ref_h[mask].mean())**2)
    r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else np.nan
    return dict(name=label, n=n, ME=me, MAE=mae, RMSE=rmse, STD=std, NMAD=nmad, R2=r2)


def print_table(results):
    hdr = f"{'DEM':<22} {'N':>7} {'ME(m)':>8} {'MAE(m)':>8} {'RMSE(m)':>9} {'STD(m)':>8} {'NMAD(m)':>9} {'R2':>7}"
    print('\n' + '='*78)
    print('  ICeSat-2 EGM2008 Validation — HMA Tile-503')
    print('='*78)
    print(hdr); print('-'*78)
    for r in results:
        print(f"  {r['name']:<20} {r['n']:>7,} {r['ME']:>+8.2f} {r['MAE']:>8.2f} "
              f"{r['RMSE']:>9.2f} {r['STD']:>8.2f} {r['NMAD']:>9.2f} {r['R2']:>7.4f}")
    print('='*78)


def save_validation_csv(results):
    import csv
    out = OUT_DIR / 'tile503_validation_EGM08.csv'
    with open(str(out), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['DEM','N','ME_m','MAE_m','RMSE_m','STD_m','NMAD_m','R2'])
        w.writeheader()
        for r in results:
            w.writerow({
                'DEM':    r['name'],
                'N':      r['n'],
                'ME_m':   round(r['ME'],   4),
                'MAE_m':  round(r['MAE'],  4),
                'RMSE_m': round(r['RMSE'], 4),
                'STD_m':  round(r['STD'],  4),
                'NMAD_m': round(r['NMAD'], 4),
                'R2':     round(r['R2'],   6),
            })
    print(f'\n  CSV: {out}')


def save_plots(results, lons_ice, lats_ice):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  matplotlib not installed - skipping plots (pip install matplotlib)')
        return

    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(6*n, 10))
    if n == 1: axes = axes.reshape(2, 1)
    colors = ['#2196F3','#4CAF50','#FF5722','#9C27B0','#FF9800','#00BCD4']

    for i, r in enumerate(results):
        c = colors[i % len(colors)]
        ref_h = r['ref_h']; dem_h = r['dem_h']
        d = dem_h - ref_h
        ax = axes[0, i]
        ax.scatter(ref_h, dem_h, s=3, alpha=0.3, color=c, rasterized=True)
        lo, hi = min(ref_h.min(), dem_h.min()), max(ref_h.max(), dem_h.max())
        ax.plot([lo,hi],[lo,hi],'k--',lw=1)
        ax.set_xlabel('ICeSat-2 EGM2008 (m)'); ax.set_ylabel('DEM EGM2008 (m)')
        ax.set_title(f"{r['name']}\nRMSE={r['RMSE']:.2f}m R2={r['R2']:.4f} N={r['n']:,}")

        ax2 = axes[1, i]
        ax2.hist(d, bins=60, color=c, alpha=0.75, edgecolor='none')
        ax2.axvline(0, color='k', lw=1)
        ax2.axvline(r['ME'], color='red', lw=1.5, ls='--', label=f"ME={r['ME']:+.2f}m")
        ax2.set_xlabel('DEM - ICeSat-2 (m)'); ax2.set_ylabel('Count')
        ax2.set_title(f"Residuals NMAD={r['NMAD']:.2f}m STD={r['STD']:.2f}m")
        ax2.legend(fontsize=8)

    fig.suptitle('ICeSat-2 EGM2008 Validation — HMA Tile-503 (Manali)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = OUT_DIR / 'tile503_validation_EGM08.png'
    fig.savefig(str(out), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Plot: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_start = time.time()
    print('=' * 72)
    print('  HMA Tile-503 Void Fill — EGM2008 Unified Datum Pipeline')
    print('=' * 72)

    # ── Sanity checks ──────────────────────────────────────────────────────
    if HMA_RAW is None:
        print('ERROR: HMA tile-503 TIF not found. Place it in:', BASE)
        sys.exit(1)
    if COP_RAW is None:
        print('ERROR: Copernicus tile-503 TIF not found.')
        sys.exit(1)

    print(f'  HMA tile-503 : {HMA_RAW}')
    print(f'  Copernicus   : {COP_RAW}')

    # ── Reference grid from HMA ────────────────────────────────────────────
    ref_transform, ref_crs, H, W, HMA_ND = get_ref_meta(HMA_RAW)
    print(f'  Grid: {W}x{H}, CRS: {ref_crs.to_epsg()}')

    # Tile WGS84 bbox
    wmin, smin, emax, nmax = transform_bounds(
        ref_crs, pyproj.CRS.from_epsg(4326),
        ref_transform.c, ref_transform.f + H * ref_transform.e,
        ref_transform.c + W * ref_transform.a, ref_transform.f,
    )
    BBOX = (wmin, smin, emax, nmax)
    print(f'  WGS84 bbox: W={wmin:.3f} S={smin:.3f} E={emax:.3f} N={nmax:.3f}')

    # ── Build lon/lat grids for pixel-wise EGM2008 conversion ─────────────
    print('\n-- Building coordinate grids --')
    col_idx = np.arange(W)
    row_idx = np.arange(H)
    xs_grid = ref_transform.c + (col_idx + 0.5) * ref_transform.a   # (W,)
    ys_grid = ref_transform.f + (row_idx + 0.5) * ref_transform.e   # (H,)
    xs_2d, ys_2d = np.meshgrid(xs_grid, ys_grid)                    # (H, W)

    proj_to_geo = Transformer.from_crs(ref_crs, pyproj.CRS.from_epsg(4326), always_xy=True)
    lon_grid, lat_grid = proj_to_geo.transform(xs_2d.ravel(), ys_2d.ravel())
    lon_grid = lon_grid.reshape(H, W).astype('float32')
    lat_grid = lat_grid.reshape(H, W).astype('float32')
    print(f'  lon range: {lon_grid.min():.3f} - {lon_grid.max():.3f}')
    print(f'  lat range: {lat_grid.min():.3f} - {lat_grid.max():.3f}')

    # ── Build EGM2008 transformers ─────────────────────────────────────────
    print('\n-- Building EGM2008 transformers (may download grids on first run) --')
    t_ellips_egm08 = _make_ellips_to_egm08_transformer()
    # Make available globally for the two-step EGM96 fallback path
    _GLOBAL_T_ELLIPS_EGM08 = t_ellips_egm08
    t_egm96_egm08  = _make_egm96_to_egm08_transformer()
    print('  Transformers ready.')

    # ── STEP 1: Convert HMA to EGM2008 ────────────────────────────────────
    print('\n-- STEP 1: HMA ellipsoidal -> EGM2008 --')
    convert_raster_to_egm08(HMA_RAW, HMA_EGM08, 'ellipsoidal', t_ellips_egm08)

    # ── STEP 2: Download + convert ALOS ───────────────────────────────────
    print('\n-- STEP 2: ALOS AW3D30 --')
    download_alos(BBOX)
    if ALOS_EGM08.exists():
        print(f'  ALOS EGM2008 already exists: {ALOS_EGM08.name}')
    else:
        print('  Aligning ALOS to HMA grid then converting EGM96 -> EGM2008...')
        # First align raw ALOS (EGM96, geographic) to HMA grid
        _alos_aligned_egm96 = OUT_DIR / 'tile503_ALOS_aligned_egm96.tif'
        if not _alos_aligned_egm96.exists():
            arr = load_aligned(ALOS_RAW_TIF, ref_transform, ref_crs, H, W)
            save_tif(arr, _alos_aligned_egm96, ref_transform, ref_crs)
            del arr; gc.collect()
        convert_raster_to_egm08(_alos_aligned_egm96, ALOS_EGM08,
                                 'egm96', t_egm96_egm08)

    # ── STEP 3: Align Copernicus (already EGM2008) ─────────────────────────
    print('\n-- STEP 3: Copernicus alignment (already EGM2008) --')
    if COP_ALIGNED.exists():
        print(f'  Already aligned: {COP_ALIGNED.name}')
    else:
        print('  Aligning Copernicus to HMA 8m grid...')
        arr = load_aligned(COP_RAW, ref_transform, ref_crs, H, W)
        save_tif(arr, COP_ALIGNED, ref_transform, ref_crs)
        print(f'  Saved: {COP_ALIGNED.name} ({COP_ALIGNED.stat().st_size/1e6:.0f} MB)')
        del arr; gc.collect()

    # ── STEP 4: Download Sentinel-2 ───────────────────────────────────────
    print('\n-- STEP 4: Sentinel-2 --')
    download_sentinel2(BBOX)

    # ── STEP 5: Download ICeSat-2 ─────────────────────────────────────────
    print('\n-- STEP 5: ICeSat-2 ATL06 --')
    download_icesat2(BBOX)

    # ── STEP 6: Extract ICeSat-2 & convert to EGM2008 ────────────────────
    print('\n-- STEP 6: ICeSat-2 EGM2008 extraction --')
    lons_ice, lats_ice, h_ice_egm08 = extract_icesat2_egm08(BBOX, t_ellips_egm08)

    # ── STEP 7: Load EGM2008 grids ────────────────────────────────────────
    print('\n-- STEP 7: Loading EGM2008 grids --')
    with rasterio.open(str(HMA_EGM08)) as s:
        hma_egm08 = s.read(1).astype('float32')
        nd = s.nodata or -9999.0
    hma_egm08[hma_egm08 == nd] = np.nan
    hma_egm08[~np.isfinite(hma_egm08)] = np.nan
    void_mask = ~np.isfinite(hma_egm08)
    print(f'  HMA EGM2008: void={void_mask.mean()*100:.1f}%  '
          f'elev={np.nanmin(hma_egm08):.0f}-{np.nanmax(hma_egm08):.0f}m')

    with rasterio.open(str(COP_ALIGNED)) as s:
        cop = s.read(1).astype('float32')
    cop[cop == (s.nodata or -9999.0)] = np.nan

    with rasterio.open(str(ALOS_EGM08)) as s:
        alos = s.read(1).astype('float32')
    alos[alos == (s.nodata or -9999.0)] = np.nan

    print(f'  Copernicus EGM2008 range: {np.nanmin(cop):.0f}-{np.nanmax(cop):.0f}m')
    print(f'  ALOS EGM2008 range: {np.nanmin(alos):.0f}-{np.nanmax(alos):.0f}m')

    # ── STEP 8: DSF ───────────────────────────────────────────────────────
    print('\n-- STEP 8: Delta Surface Fill --')
    run_dsf(hma_egm08, cop,  DSF_COP,  ref_transform, ref_crs, 'DSF+Copernicus')
    run_dsf(hma_egm08, alos, DSF_ALOS, ref_transform, ref_crs, 'DSF+ALOS')

    # ── STEP 9: GBM ───────────────────────────────────────────────────────
    print('\n-- STEP 9: GBM void fill --')
    run_gbm(hma_egm08, cop,  GBM_COP,  ref_transform, ref_crs,
            lon_grid, lat_grid, lons_ice, lats_ice, h_ice_egm08,
            S2_DIR, 'GBM+Copernicus')
    gc.collect()
    run_gbm(hma_egm08, alos, GBM_ALOS, ref_transform, ref_crs,
            lon_grid, lat_grid, lons_ice, lats_ice, h_ice_egm08,
            S2_DIR, 'GBM+ALOS')
    gc.collect()

    # ── STEP 10: Validation ───────────────────────────────────────────────
    print('\n-- STEP 10: Validation vs ICeSat-2 EGM2008 --')

    dems_to_validate = [
        ('DSF+COP',    DSF_COP),
        ('DSF+ALOS',   DSF_ALOS),
        ('GBM+COP',    GBM_COP),
        ('GBM+ALOS',   GBM_ALOS),
    ]
    # Include CRPAG if Colab already produced them
    if CRPAG_COP.exists():  dems_to_validate.append(('CRPAG+COP',  CRPAG_COP))
    if CRPAG_ALOS.exists(): dems_to_validate.append(('CRPAG+ALOS', CRPAG_ALOS))

    results = []
    for label, path in dems_to_validate:
        print(f'  Sampling {label}...')
        h_dem = sample_dem_at_points(path, lons_ice, lats_ice)
        m = metrics(h_dem, h_ice_egm08, label)
        # Attach arrays for plotting
        ok = np.isfinite(h_dem) & np.isfinite(h_ice_egm08)
        m['dem_h'] = h_dem[ok]; m['ref_h'] = h_ice_egm08[ok]
        results.append(m)

    print_table(results)
    save_validation_csv(results)
    save_plots(results, lons_ice, lats_ice)

    elapsed = (time.time() - t_start) / 60
    print(f'\nTotal runtime: {elapsed:.1f} min')
    print(f'Outputs in: {OUT_DIR}')
    print('\nNOTE: CRPAG outputs (tile503_CRPAG_COP_EGM08.tif, tile503_CRPAG_ALOS_EGM08.tif)')
    print('      must be generated separately using the Colab script:')
    print('      tile503_crpag_egm08_colab.py')
    print('      Place outputs in:', OUT_DIR)
    print('      Then re-run this script to include CRPAG in validation.')
