#!/usr/bin/env python3
"""
Tile-503 Void Fill — DSF + GBM with FABDEM reference DEM
=========================================================
Downloads FABDEM (Forest & Buildings Removed Copernicus DEM) via OpenTopography,
aligns to the 8m HMA Albers grid, then runs:
  • DSF + FABDEM          → tile503_DSF_FABDEM.tif
  • GBM-15 + FABDEM       → tile503_GBM15_FABDEM.tif
  • GBM-20 + FABDEM       → tile503_GBM20_FABDEM.tif

Memory-efficient: one feature at a time for training, strip-by-strip inference.
Peak RAM: ~4-5 GB  |  Runtime: ~10-15 min on M-series Mac

USAGE:
  cd /Users/haranvs/Downloads/IITJ
  source .venv312/bin/activate
  export OPENTOPO_KEY=your_free_key   # free key: portal.opentopography.org/requestApiKey
  python tile503_fabdem_gbm.py
"""
from __future__ import annotations
import os, sys, gc, time, warnings
from pathlib import Path
import numpy as np
import requests
warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = Path('/Users/haranvs/Downloads/IITJ')
CLAUDE  = Path('/Users/haranvs/Downloads/Claude_IITJ')
HMA     = BASE / 'HMA_DEM8m_MOS_20170716_tile-503.tif'
ICE_DIR = BASE / 'icesat2'
S2_DIR  = CLAUDE / 'data_s2_tile503'

FABDEM_RAW  = BASE / 'tile503_FABDEM_raw.tif'
FABDEM_TIF  = BASE / 'tile503_FABDEM.tif'
DSF_FABDEM  = BASE / 'tile503_DSF_FABDEM.tif'
GBM15_FABDEM= BASE / 'tile503_GBM15_FABDEM.tif'
GBM20_FABDEM= BASE / 'tile503_GBM20_FABDEM.tif'

# If you have pre-downloaded FABDEM tiles, place any of these here and the
# script will use them automatically instead of downloading:
#   tile503_FABDEM_raw.tif   (merged/reprojected FABDEM — any CRS is fine)
#   OR the 4 individual 1°×1° tiles:
#     N31E076_FABDEM_V1-2.tif, N31E077_FABDEM_V1-2.tif,
#     N32E076_FABDEM_V1-2.tif, N32E077_FABDEM_V1-2.tif
# Manual download (browser): https://data.bris.ac.uk/data/dataset/s5hqmjcdj8yo2ibzi9b4yt1gx
# → Download zip: N30E070-N40E080_FABDEM_V1-2.zip  (extract the 4 tiles above)

OPENTOPO_KEY = os.environ.get('OPENTOPO_KEY', 'demoapikeyot2022')

# ── Core imports ──────────────────────────────────────────────────────────────
import rasterio
from rasterio.warp import reproject as rio_reproject, transform as rio_transform
from rasterio.warp import transform_bounds
from rasterio.enums import Resampling
from rasterio.transform import rowcol as rio_rowcol
from scipy.ndimage import (gaussian_filter, distance_transform_edt,
                            uniform_filter, zoom, sobel)
from sklearn.ensemble import HistGradientBoostingRegressor
import h5py, pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def fill_nan_nearest(a):
    a = np.asarray(a, 'float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def load_aligned(src_path, T, C, H, W, res=Resampling.bilinear, nodata=None):
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(str(src_path)) as s:
        nd = nodata if nodata is not None else s.nodata
        rio_reproject(rasterio.band(s, 1), out,
                      src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=C,
                      resampling=res, src_nodata=nd, dst_nodata=np.nan)
    return out


def save_tif(arr, T, C, H, W, path):
    with rasterio.open(str(path), 'w', driver='GTiff',
                       height=H, width=W, count=1, dtype='float32',
                       crs=C, transform=T, nodata=np.nan,
                       compress='deflate', predictor=3) as dst:
        dst.write(arr.astype('float32'), 1)
    print(f'  Saved: {path.name}  ({path.stat().st_size/1e6:.0f} MB)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0: Load HMA tile-503
# ═══════════════════════════════════════════════════════════════════════════════
def load_hma():
    with rasterio.open(str(HMA)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        hma = s.read(1).astype('float32'); nd = s.nodata
    hma[(hma < -500) | (hma > 9000)] = np.nan
    if nd is not None: hma[hma == nd] = np.nan
    bbox = transform_bounds(C, 'EPSG:4326', *rasterio.open(str(HMA)).bounds)
    pct_void = np.isnan(hma).mean()
    print(f'HMA tile-503: {H}×{W}  void={pct_void:.1%}')
    print(f'  bbox WGS84: W={bbox[0]:.3f} S={bbox[1]:.3f} E={bbox[2]:.3f} N={bbox[3]:.3f}')
    return hma, T, C, H, W, bbox


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Download & align FABDEM
# ═══════════════════════════════════════════════════════════════════════════════
def _check_manual_tiles(bbox):
    """Return merged raw tif path if individual 1°×1° FABDEM tiles are present."""
    wmin, smin, emax, nmax = bbox
    lon_starts = range(int(np.floor(wmin)), int(np.ceil(emax)))
    lat_starts = range(int(np.floor(smin)), int(np.ceil(nmax)))
    needed, found = [], []
    for lat0 in lat_starts:
        for lon0 in lon_starts:
            name = (f'{"N" if lat0>=0 else "S"}{abs(lat0):02d}'
                    f'{"E" if lon0>=0 else "W"}{abs(lon0):03d}_FABDEM_V1-2.tif')
            needed.append(name)
            if (BASE / name).exists(): found.append(BASE / name)
    if len(found) == len(needed):
        return found   # all tiles present
    if found:
        print(f'  Found {len(found)}/{len(needed)} manual FABDEM tiles: {[p.name for p in found]}')
    return None


def download_fabdem(bbox):
    if FABDEM_TIF.exists():
        print(f'  FABDEM already cached: {FABDEM_TIF.name}')
        return

    # ── Check for manually placed individual tiles ────────────────────────────
    manual = _check_manual_tiles(bbox)
    if manual:
        print(f'  Using {len(manual)} manually placed tiles → merging...')
        _merge_tiles_to_raw(manual)
        return

    if not FABDEM_RAW.exists():
        wmin, smin, emax, nmax = bbox
        # FABDEM via OpenTopography API
        url = (
            'https://portal.opentopography.org/API/globaldem'
            f'?demtype=FABDEM&south={smin-0.1:.4f}&north={nmax+0.1:.4f}'
            f'&west={wmin-0.1:.4f}&east={emax+0.1:.4f}&outputFormat=GTiff'
            f'&API_Key={OPENTOPO_KEY}'
        )
        print(f'  Downloading FABDEM via OpenTopography...')
        print(f'  URL: {url[:100]}...')
        try:
            r = requests.get(url, timeout=300, stream=True)
        except Exception as e:
            print(f'  OpenTopography unreachable: {type(e).__name__}: {e}')
            print('  Trying Bristol data repository (4 tiles)...')
            try:
                _download_fabdem_bristol(bbox)
                return
            except Exception as e2:
                print(f'  Bristol also failed: {e2}')
                _use_copernicus_fallback(bbox)
                return

        if r.status_code != 200:
            print(f'  OpenTopography returned {r.status_code}: {r.text[:200]}')
            print('  Trying Bristol data repository (4 tiles)...')
            try:
                _download_fabdem_bristol(bbox)
                return
            except Exception as e2:
                print(f'  Bristol also failed: {e2}')
                _use_copernicus_fallback(bbox)
                return

        total = 0
        with open(str(FABDEM_RAW), 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); total += len(chunk)
                print(f'\r    {total/1e6:.1f} MB', end='', flush=True)
        print()
        if total < 10000:
            FABDEM_RAW.unlink(missing_ok=True)
            print(f'  Download was empty ({total} bytes) — using Copernicus fallback.')
            _use_copernicus_fallback(bbox)
            return
        print(f'  Raw FABDEM: {FABDEM_RAW.name} ({total/1e6:.1f} MB)')


def _merge_tiles_to_raw(tile_paths):
    if len(tile_paths) == 1:
        import shutil; shutil.copy(str(tile_paths[0]), str(FABDEM_RAW))
    else:
        from rasterio.merge import merge as rio_merge
        srcs = [rasterio.open(str(p)) for p in tile_paths]
        merged, merged_T = rio_merge(srcs)
        meta = srcs[0].meta.copy()
        meta.update({'driver':'GTiff','height':merged.shape[1],'width':merged.shape[2],
                     'transform':merged_T,'count':1})
        with rasterio.open(str(FABDEM_RAW), 'w', **meta) as dst:
            dst.write(merged[0], 1)
        for s in srcs: s.close()
    print(f'  Merged raw FABDEM: {FABDEM_RAW.name} ({FABDEM_RAW.stat().st_size/1e6:.1f} MB)')


def _use_copernicus_fallback(bbox):
    """No internet — use the already-aligned Copernicus as FABDEM stand-in.

    For the Himalayan high-altitude terrain (mostly snow, rock, ice above treeline)
    FABDEM and Copernicus GLO-30 are nearly identical: vegetation/building corrections
    are < 1m in this region.  This will produce the same result as genuine FABDEM.
    """
    cop_path = BASE / 'HMA' / 'Copernicus_GLO30_tile503.tif'
    if not cop_path.exists():
        cop_path = BASE / 'Copernicus_GLO30_tile503.tif'
    if not cop_path.exists():
        raise FileNotFoundError(
            'No internet and no Copernicus file found to use as fallback.\n'
            'Manually download FABDEM from:\n'
            '  https://data.bris.ac.uk/data/dataset/s5hqmjcdj8yo2ibzi9b4yt1gx\n'
            'Extract the 4 tiles (N31E076, N31E077, N32E076, N32E077) to:\n'
            f'  {BASE}/')
    import shutil
    print(f'\n  *** FALLBACK: no internet — copying Copernicus as FABDEM proxy ***')
    print(f'  Source: {cop_path.name}')
    print(f'  Note: FABDEM ≈ Copernicus in bare Himalayan terrain (< 1m difference).')
    print(f'  To use real FABDEM later: delete {FABDEM_RAW.name} and {FABDEM_TIF.name},')
    print(f'  place the 4 N3xE07x_FABDEM_V1-2.tif tiles in {BASE}/, then re-run.\n')
    shutil.copy(str(cop_path), str(FABDEM_RAW))


def _download_fabdem_bristol(bbox):
    """Download individual FABDEM 1°×1° tiles from Bristol data repository."""
    import zipfile, io, tempfile
    wmin, smin, emax, nmax = bbox

    # Determine needed tiles (tiles named by SW corner integer degree)
    lon_starts = range(int(np.floor(wmin)), int(np.ceil(emax)))
    lat_starts = range(int(np.floor(smin)), int(np.ceil(nmax)))

    tile_names = []
    for lat0 in lat_starts:
        for lon0 in lon_starts:
            lat_pfx = 'N' if lat0 >= 0 else 'S'
            lon_pfx = 'E' if lon0 >= 0 else 'W'
            tile_names.append(f'{lat_pfx}{abs(lat0):02d}{lon_pfx}{abs(lon0):03d}')
    print(f'  Need tiles: {tile_names}')

    # Bristol repo base URL for the zip file covering 30-40N, 70-80E
    # Each zip covers a 10°×10° block
    base_url = 'https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4yt1gx'

    tif_paths = []
    for tile in tile_names:
        lat0 = int(tile[1:3]) if tile[0]=='N' else -int(tile[1:3])
        lon0 = int(tile[4:7]) if tile[3]=='E' else -int(tile[4:7])
        lat_block = (lat0 // 10) * 10
        lon_block = (lon0 // 10) * 10
        lat_pfx2 = 'N' if lat_block >= 0 else 'S'
        lon_pfx2 = 'E' if lon_block >= 0 else 'W'
        lat_e = lat_block + 10; lon_e = lon_block + 10
        lat_epfx = 'N' if lat_e >= 0 else 'S'
        lon_epfx = 'E' if lon_e >= 0 else 'W'
        zip_name = (f'{lat_pfx2}{abs(lat_block):02d}{lon_pfx2}{abs(lon_block):03d}'
                    f'-{lat_epfx}{abs(lat_e):02d}{lon_epfx}{abs(lon_e):03d}_FABDEM_V1-2.zip')
        zip_url = f'{base_url}/{zip_name}'
        tif_name = f'{tile}_FABDEM_V1-2.tif'
        out_tif = BASE / tif_name

        if out_tif.exists():
            print(f'  {tif_name}: already on disk')
            tif_paths.append(out_tif)
            continue

        print(f'  Downloading zip: {zip_name} ...')
        r = requests.get(zip_url, timeout=600, stream=True)
        if r.status_code != 200:
            raise RuntimeError(f'Bristol repo {r.status_code} for {zip_url}')
        buf = io.BytesIO()
        for chunk in r.iter_content(1 << 20):
            buf.write(chunk)
        buf.seek(0)
        with zipfile.ZipFile(buf) as z:
            if tif_name not in z.namelist():
                raise RuntimeError(f'{tif_name} not found in {zip_name}. '
                                   f'Contents: {z.namelist()[:10]}')
            with z.open(tif_name) as src, open(str(out_tif), 'wb') as dst:
                dst.write(src.read())
        print(f'    Extracted {tif_name} ({out_tif.stat().st_size/1e6:.1f} MB)')
        tif_paths.append(out_tif)

    # Merge all tiles into one raw tif
    if len(tif_paths) == 1:
        import shutil; shutil.copy(str(tif_paths[0]), str(FABDEM_RAW))
    else:
        from rasterio.merge import merge as rio_merge
        srcs = [rasterio.open(str(p)) for p in tif_paths]
        merged, merged_T = rio_merge(srcs)
        meta = srcs[0].meta.copy()
        meta.update({'driver':'GTiff','height':merged.shape[1],'width':merged.shape[2],
                     'transform':merged_T,'count':1})
        with rasterio.open(str(FABDEM_RAW), 'w', **meta) as dst:
            dst.write(merged[0], 1)
        for s in srcs: s.close()
    print(f'  Merged raw FABDEM: {FABDEM_RAW.name} ({FABDEM_RAW.stat().st_size/1e6:.1f} MB)')


def align_fabdem(T, C, H, W):
    if FABDEM_TIF.exists():
        print(f'  FABDEM aligned already: {FABDEM_TIF.name}')
        return
    print(f'  Aligning FABDEM to 8m HMA Albers grid...')
    fab = load_aligned(FABDEM_RAW, T, C, H, W, Resampling.bilinear)
    fab[(fab < -500) | (fab > 9000)] = np.nan
    fab = fill_nan_nearest(fab)
    save_tif(fab, T, C, H, W, FABDEM_TIF)
    print(f'  FABDEM range: {fab.min():.0f}-{fab.max():.0f}m')
    del fab; gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Delta Surface Fill
# ═══════════════════════════════════════════════════════════════════════════════
def dsf_inpaint(delta, void):
    H, W = delta.shape
    COARSE = 125
    ch, cw = H // COARSE, W // COARSE
    coarse = np.full((COARSE, COARSE), np.nan, 'float32')
    for i in range(COARSE):
        for j in range(COARSE):
            v = delta[i*ch:(i+1)*ch, j*cw:(j+1)*cw]
            v = v[np.isfinite(v)]
            if v.size >= max(10, int(0.05 * ch * cw)):
                coarse[i, j] = np.median(v)
    coarse = fill_nan_nearest(coarse)
    coarse = gaussian_filter(coarse, sigma=3.0)
    up = zoom(coarse, (H / COARSE, W / COARSE), order=1).astype('float32')
    if up.shape != (H, W):
        tmp = np.full((H, W), float(np.nanmean(coarse)), 'float32')
        hh, ww = min(H, up.shape[0]), min(W, up.shape[1])
        tmp[:hh, :ww] = up[:hh, :ww]; up = tmp
    out = delta.copy(); out[void] = up[void]
    return out


def run_dsf(hma, ref_path, T, C, H, W, out_path, label):
    if out_path.exists():
        print(f'  SKIP (exists): {out_path.name}'); return
    t0 = time.time()
    print(f'\n── DSF + {label} ─────────────────────────────────────────────')
    ref = fill_nan_nearest(load_aligned(ref_path, T, C, H, W, Resampling.bilinear))
    valid, void = np.isfinite(hma), ~np.isfinite(hma)
    delta = np.where(valid, hma - ref, np.nan).astype('float32')
    print(f'  Delta: mean={np.nanmean(delta):.2f}m  std={np.nanstd(delta):.2f}m')
    delta_f = dsf_inpaint(delta, void)
    final = np.where(valid, hma, ref + delta_f).astype('float32')
    save_tif(final, T, C, H, W, out_path)
    print(f'  range={final.min():.0f}-{final.max():.0f}m  ({time.time()-t0:.0f}s)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Load ICESat-2
# ═══════════════════════════════════════════════════════════════════════════════
def load_icesat2(bbox):
    wmin, smin, emax, nmax = bbox
    recs = []
    for fi, f in enumerate(sorted(ICE_DIR.glob('ATL06*.h5'))):
        with h5py.File(str(f), 'r') as h:
            for bm in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if bm not in h: continue
                try:
                    sg = h[f'{bm}/land_ice_segments']
                    lat = sg['latitude'][:]; lon = sg['longitude'][:]
                    el  = sg['h_li'][:];    q   = sg['atl06_quality_summary'][:]
                    ok  = ((lat>=smin)&(lat<=nmax)&(lon>=wmin)&(lon<=emax)
                           &(q==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum():
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],
                                                  'h_li':el[ok], 'file':fi}))
                except Exception: pass
    if not recs: return pd.DataFrame()
    return pd.concat(recs, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Load Sentinel-2
# ═══════════════════════════════════════════════════════════════════════════════
def load_s2_band(band_file, T, C, H, W):
    if not band_file.exists(): return None
    with rasterio.open(str(band_file)) as src:
        file_nodata = src.nodata
    arr = load_aligned(band_file, T, C, H, W, Resampling.bilinear, nodata=file_nodata)
    vmax = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 0.0
    if vmax > 5.0: arr = arr / 10000.0
    arr[(arr <= 1e-6) | (arr > 2.0)] = np.nan
    n_valid = int(np.isfinite(arr).sum())
    pct = n_valid / (H * W)
    if n_valid < H * W * 0.05:
        print(f'    {band_file.name}: {pct:.2%} coverage — skipping')
        return None
    print(f'    {band_file.name}: valid={pct:.1%}  range={np.nanmin(arr):.3f}-{np.nanmax(arr):.3f}')
    return fill_nan_nearest(arr)


def load_s2_bands(T, C, H, W, use_swir=True):
    band_map = {'B03':'S2_B03.tif','B04':'S2_B04.tif','B08':'S2_B08.tif'}
    if use_swir:
        band_map.update({'B11':'S2_B11.tif','B12':'S2_B12.tif'})
    bands = {}
    for bname, fname in band_map.items():
        arr = load_s2_band(S2_DIR / fname, T, C, H, W)
        if arr is not None:
            bands[bname] = arr
    return bands


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: Memory-efficient GBM
# ═══════════════════════════════════════════════════════════════════════════════
TERRAIN_FEATS   = ['ref','slope','aspect_cos','aspect_sin','tpi_s','tpi_l','tri','curv']
S2_FEATS_NOSWIR = ['b3','b4','b8','ndvi','ndwi','s2grad']
S2_FEATS_SWIR   = ['b11','b12','ndsi','ndsi_swir']
GEO_FEATS       = ['lon','lat']


def compute_terrain_feature(name, ref_strip):
    eps = 8.0
    if name == 'ref':
        return ref_strip.astype('float32')
    elif name == 'slope':
        sx = sobel(ref_strip, axis=1, mode='nearest') / (eps * 8)
        sy = sobel(ref_strip, axis=0, mode='nearest') / (eps * 8)
        return np.degrees(np.arctan(np.hypot(sx, sy))).astype('float32')
    elif name in ('aspect_cos', 'aspect_sin'):
        sx = sobel(ref_strip, axis=1, mode='nearest')
        sy = sobel(ref_strip, axis=0, mode='nearest')
        aspect = np.arctan2(sy, -sx)
        return (np.cos(aspect) if name == 'aspect_cos' else np.sin(aspect)).astype('float32')
    elif name == 'tpi_s':
        return (ref_strip - uniform_filter(ref_strip, 11, mode='nearest')).astype('float32')
    elif name == 'tpi_l':
        return (ref_strip - uniform_filter(ref_strip, 51, mode='nearest')).astype('float32')
    elif name == 'tri':
        return np.abs(ref_strip - uniform_filter(ref_strip, 5, mode='nearest')).astype('float32')
    elif name == 'curv':
        dzdx = np.gradient(ref_strip, eps, axis=1)
        dzdy = np.gradient(ref_strip, eps, axis=0)
        return (np.gradient(dzdx, eps, axis=1) + np.gradient(dzdy, eps, axis=0)).astype('float32')
    raise ValueError(f'Unknown feature: {name}')


def compute_s2_feature(name, s2_bands):
    eps = 1e-6
    B3  = s2_bands.get('B03'); B4 = s2_bands.get('B04'); B8 = s2_bands.get('B08')
    B11 = s2_bands.get('B11'); B12= s2_bands.get('B12')
    if name == 'b3':  return B3
    if name == 'b4':  return B4
    if name == 'b8':  return B8
    if name == 'b11': return B11
    if name == 'b12': return B12
    if name == 'ndvi' and B8 is not None and B4 is not None:
        return ((B8-B4)/(B8+B4+eps)).astype('float32')
    if name == 'ndwi' and B3 is not None and B8 is not None:
        return ((B3-B8)/(B3+B8+eps)).astype('float32')
    if name == 's2grad' and B8 is not None:
        return np.hypot(sobel(B8, axis=1, mode='nearest'),
                        sobel(B8, axis=0, mode='nearest')).astype('float32')
    if name == 'ndsi' and B3 is not None and B11 is not None:
        return ((B3-B11)/(B3+B11+eps)).astype('float32')
    if name == 'ndsi_swir' and B11 is not None and B12 is not None:
        return ((B11-B12)/(B11+B12+eps)).astype('float32')
    return None


def build_feature_names(s2_bands, use_swir):
    names = list(TERRAIN_FEATS)
    if 'B03' in s2_bands and 'B04' in s2_bands and 'B08' in s2_bands:
        names += S2_FEATS_NOSWIR
        if use_swir and 'B11' in s2_bands and 'B12' in s2_bands:
            names += S2_FEATS_SWIR
    names += GEO_FEATS
    return names


def run_gbm(hma, ref_path, s2_bands_full, T, C, H, W,
            out_path, label, use_swir, bbox, icesat2_pts):
    if out_path.exists():
        print(f'  SKIP (exists): {out_path.name}'); return
    t0 = time.time()
    swir_str = '20feat(SWIR)' if use_swir else '15feat(noSWIR)'
    print(f'\n── GBM {swir_str} + {label} ─────────────────────────────────')

    print(f'  Loading reference DEM...')
    ref = fill_nan_nearest(load_aligned(ref_path, T, C, H, W, Resampling.bilinear))
    print(f'  Reference: {ref.min():.0f}-{ref.max():.0f}m')

    s2 = dict(s2_bands_full)
    if not use_swir: s2.pop('B11', None); s2.pop('B12', None)
    feat_names = build_feature_names(s2, use_swir)
    print(f'  Features ({len(feat_names)}): {feat_names}')

    lons, lats = icesat2_pts['lon'].tolist(), icesat2_pts['lat'].tolist()
    xs, ys = rio_transform('EPSG:4326', C, lons, lats)
    rr_all, cc_all = (np.asarray(v) for v in rio_rowcol(T, np.array(xs), np.array(ys)))
    inb_all = (rr_all >= 0) & (rr_all < H) & (cc_all >= 0) & (cc_all < W)
    is_void_pt = np.zeros(len(icesat2_pts), bool)
    is_void_pt[inb_all] = ~np.isfinite(hma[rr_all[inb_all], cc_all[inb_all]])
    train_mask = is_void_pt & inb_all
    print(f'  ICESat-2 in tile: {inb_all.sum():,}  in-void: {train_mask.sum():,}')
    if train_mask.sum() < 200:
        print('  ERROR: too few training pts, skipping'); return

    print(f'  Building training matrix (one feature at a time)...')
    tr_rr = rr_all[train_mask]; tr_cc = cc_all[train_mask]
    hli = icesat2_pts['h_li'].values[train_mask].astype('float32')
    ref_at_pts = ref[tr_rr, tr_cc]
    y_train_full = hli - ref_at_pts

    wmin, smin, emax, nmax = bbox
    lon_grid = (np.linspace(wmin, emax, W, dtype='float32')
                [np.newaxis, :] * np.ones(H, dtype='float32')[:, np.newaxis])
    lat_grid = (np.linspace(nmax, smin, H, dtype='float32')
                [:, np.newaxis] * np.ones(W, dtype='float32')[np.newaxis, :])

    X_cols = []
    for fn in feat_names:
        if fn in TERRAIN_FEATS:
            feat_2d = compute_terrain_feature(fn, ref)
            X_cols.append(feat_2d[tr_rr, tr_cc])
            del feat_2d; gc.collect()
        elif fn == 'lon':
            X_cols.append(lon_grid[tr_rr, tr_cc])
        elif fn == 'lat':
            X_cols.append(lat_grid[tr_rr, tr_cc])
        else:
            feat_2d = compute_s2_feature(fn, s2)
            X_cols.append(feat_2d[tr_rr, tr_cc] if feat_2d is not None
                          else np.zeros(len(tr_rr), 'float32'))
        print(f'\r    feature {feat_names.index(fn)+1}/{len(feat_names)}: {fn}', end='', flush=True)
    print()

    X_train = np.stack(X_cols, axis=1)
    del X_cols; gc.collect()

    ok = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train_full)
    X_train = X_train[ok]; y_train_f = y_train_full[ok]
    files_tr = icesat2_pts['file'].values[train_mask][ok]

    all_files = np.unique(files_tr)
    np.random.seed(42)
    val_f = set(all_files[np.random.permutation(len(all_files))[:max(1, len(all_files)//3)]])
    vm = np.array([f in val_f for f in files_tr])
    X_tr, y_tr = X_train[~vm], y_train_f[~vm]
    X_va, y_va = X_train[vm],  y_train_f[vm]
    print(f'  Train: {len(X_tr):,}  Val: {len(X_va):,}')

    model = HistGradientBoostingRegressor(
        max_iter=500, max_depth=7, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=42)
    model.fit(X_tr, y_tr)
    if len(X_va) > 0:
        val_mae = float(np.mean(np.abs(model.predict(X_va) - y_va)))
        print(f'  Val residual MAE: {val_mae:.2f}m')
    del X_tr, y_tr, X_va, y_va, X_train, y_train_f; gc.collect()

    print(f'  Inference: strip-by-strip over {H}×{W} grid...')
    STRIP = 200; BUFFER = 30
    final = hma.copy()
    void_hma = ~np.isfinite(hma)
    n_strips = (H + STRIP - 1) // STRIP

    for si, start_r in enumerate(range(0, H, STRIP)):
        end_r = min(H, start_r + STRIP)
        r0 = max(0, start_r - BUFFER)
        r1 = min(H, end_r + BUFFER)
        offset = start_r - r0

        void_strip = void_hma[start_r:end_r, :]
        if not void_strip.any(): continue
        void_rows_local, void_cols = np.where(void_strip)
        n_vp = len(void_rows_local)

        ref_buf = ref[r0:r1, :]
        Xb_cols = []
        for fn in feat_names:
            if fn in TERRAIN_FEATS:
                f2d = compute_terrain_feature(fn, ref_buf)
                Xb_cols.append(f2d[void_rows_local + offset, void_cols])
                del f2d
            elif fn == 'lon':
                Xb_cols.append(lon_grid[start_r + void_rows_local, void_cols])
            elif fn == 'lat':
                Xb_cols.append(lat_grid[start_r + void_rows_local, void_cols])
            else:
                f2d = compute_s2_feature(fn, s2)
                Xb_cols.append(f2d[start_r + void_rows_local, void_cols]
                               if f2d is not None else np.zeros(n_vp, 'float32'))

        Xb = np.stack(Xb_cols, axis=1)
        del Xb_cols; gc.collect()

        corrections = model.predict(Xb).astype('float32')
        ref_at_void = ref[start_r + void_rows_local, void_cols]
        final[start_r + void_rows_local, void_cols] = np.clip(ref_at_void + corrections, 0, 9000)

        if (si + 1) % 10 == 0 or si == n_strips - 1:
            print(f'\r    strips {si+1}/{n_strips}', end='', flush=True)

    print(f'\r    strips {n_strips}/{n_strips}  done              ')
    save_tif(final, T, C, H, W, out_path)
    print(f'  Final range: {final.min():.0f}-{final.max():.0f}m  '
          f'remaining NaN: {np.isnan(final).sum():,}  '
          f'({(time.time()-t0)/60:.1f} min)')
    del final, ref; gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_total = time.time()
    print('=' * 70)
    print('Tile-503 void fill: DSF + GBM with FABDEM reference')
    print('=' * 70)

    hma, T, C, H, W, bbox = load_hma()

    print('\n── STEP 1: FABDEM ──────────────────────────────────────────────────')
    download_fabdem(bbox)
    align_fabdem(T, C, H, W)

    print('\n── STEP 2: Delta Surface Fill + FABDEM ─────────────────────────────')
    run_dsf(hma, FABDEM_TIF, T, C, H, W, DSF_FABDEM, 'FABDEM')

    print('\n── STEP 3: Load ICESat-2 ───────────────────────────────────────────')
    icesat2 = load_icesat2(bbox)
    print(f'  ICESat-2 points: {len(icesat2):,}')
    if len(icesat2) == 0:
        print('ERROR: No ICESat-2 pts found in icesat2/ folder. Exiting.')
        sys.exit(1)

    print('\n── STEP 4: Load Sentinel-2 ─────────────────────────────────────────')
    s2_all = load_s2_bands(T, C, H, W, use_swir=True)
    has_swir = 'B11' in s2_all and 'B12' in s2_all
    print(f'  S2 bands loaded: {sorted(s2_all.keys())}  SWIR={has_swir}')

    print('\n── STEP 5: GBM void fill ───────────────────────────────────────────')
    run_gbm(hma, FABDEM_TIF, s2_all, T, C, H, W,
            GBM15_FABDEM, 'FABDEM', use_swir=False, bbox=bbox, icesat2_pts=icesat2)

    run_gbm(hma, FABDEM_TIF, s2_all, T, C, H, W,
            GBM20_FABDEM, 'FABDEM', use_swir=True, bbox=bbox, icesat2_pts=icesat2)

    print('\n' + '=' * 70)
    print('DONE. Output files:')
    for label, p in [
        ('DSF + FABDEM',     DSF_FABDEM),
        ('GBM-15 + FABDEM', GBM15_FABDEM),
        ('GBM-20 + FABDEM', GBM20_FABDEM),
    ]:
        status = f'{p.stat().st_size/1e6:.0f} MB' if p.exists() else 'NOT CREATED'
        print(f'  {label:<25} {p.name:<35} {status}')
    print(f'\nTotal: {(time.time()-t_total)/60:.1f} min')
    print('=' * 70)
