#!/usr/bin/env python3
"""
Tile-503 Void Fill — DSF + GBM methods (Mac, no GPU needed)
============================================================
Memory-efficient: never stores all feature maps at once.
  - Training: compute each feature, sample at ICESat-2 pts, delete.
  - Inference: strip-by-strip (200 rows at a time) with buffer.

ALREADY DONE (auto-skipped if file exists):
  DSF_FullTile.tif          → Delta Surface Fill + Copernicus
  GBM_FullTile.tif          → GBM 20-feat + Copernicus (previous session)

CREATES:
  tile503_ALOS.tif          → ALOS AW3D30 aligned to 8m HMA grid
  tile503_DSF_ALOS.tif      → Delta Surface Fill, ALOS reference
  tile503_GBM15_COP.tif     → GBM 15-feat (no SWIR), Copernicus ref
  tile503_GBM15_ALOS.tif    → GBM 15-feat (no SWIR), ALOS ref
  tile503_GBM20_COP.tif     → GBM 20-feat (SWIR), Copernicus ref
  tile503_GBM20_ALOS.tif    → GBM 20-feat (SWIR), ALOS ref

USAGE:
  cd /Users/haranvs/Downloads/IITJ
  source .venv312/bin/activate
  export OPENTOPO_KEY=your_free_key   # from portal.opentopography.org/requestApiKey
  python tile503_mac_methods.py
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
COP     = BASE / 'HMA' / 'Copernicus_GLO30_tile503.tif'
ICE_DIR = BASE / 'icesat2'
S2_DIR  = CLAUDE / 'data_s2_tile503'

ALOS_RAW  = BASE / 'tile503_ALOS_raw.tif'
ALOS_TIF  = BASE / 'tile503_ALOS.tif'
DSF_COP   = BASE / 'DSF_FullTile.tif'          # already done
DSF_ALOS  = BASE / 'tile503_DSF_ALOS.tif'
GBM15_COP = BASE / 'tile503_GBM15_COP.tif'
GBM15_ALOS= BASE / 'tile503_GBM15_ALOS.tif'
GBM20_COP = BASE / 'tile503_GBM20_COP.tif'
GBM20_ALOS= BASE / 'tile503_GBM20_ALOS.tif'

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
# STEP 1: Download & align ALOS AW3D30
# ═══════════════════════════════════════════════════════════════════════════════
def download_alos(bbox):
    if ALOS_TIF.exists():
        print(f'  ALOS already cached: {ALOS_TIF.name}')
        return
    if not ALOS_RAW.exists():
        wmin, smin, emax, nmax = bbox
        url = (
            'https://portal.opentopography.org/API/globaldem'
            f'?demtype=AW3D30&south={smin-0.1:.4f}&north={nmax+0.1:.4f}'
            f'&west={wmin-0.1:.4f}&east={emax+0.1:.4f}&outputFormat=GTiff'
            f'&API_Key={OPENTOPO_KEY}'
        )
        print(f'  Downloading ALOS AW3D30...')
        r = requests.get(url, timeout=180)
        if r.status_code != 200:
            raise RuntimeError(
                f'OpenTopography failed {r.status_code}: {r.text[:300]}\n'
                f'Get free key at https://portal.opentopography.org/requestApiKey')
        ALOS_RAW.write_bytes(r.content)
        print(f'  Raw ALOS: {ALOS_RAW.name} ({ALOS_RAW.stat().st_size/1e6:.1f} MB)')


def align_alos(T, C, H, W):
    if ALOS_TIF.exists():
        print(f'  ALOS aligned already: {ALOS_TIF.name}')
        return
    print(f'  Aligning ALOS to 8m HMA Albers grid...')
    alos = load_aligned(ALOS_RAW, T, C, H, W, Resampling.bilinear)
    alos = fill_nan_nearest(alos)
    save_tif(alos, T, C, H, W, ALOS_TIF)
    print(f'  ALOS range: {alos.min():.0f}-{alos.max():.0f}m')
    del alos; gc.collect()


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
    """Load one S2 band; handles both raw DN (0-10000) and reflectance (0-1)."""
    if not band_file.exists(): return None
    # Don't pass nodata=0 here — let rasterio use file's own nodata first
    with rasterio.open(str(band_file)) as src:
        file_nodata = src.nodata
    arr = load_aligned(band_file, T, C, H, W, Resampling.bilinear, nodata=file_nodata)
    # Detect and convert DN→reflectance
    vmax = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 0.0
    if vmax > 5.0:
        arr = arr / 10000.0
    # Set negative/zero/extreme to NaN
    arr[(arr <= 1e-6) | (arr > 2.0)] = np.nan
    n_valid = int(np.isfinite(arr).sum())
    pct = n_valid / (H * W)
    # Require at least 5% tile coverage for S2 to be useful
    if n_valid < H * W * 0.05:
        print(f'    {band_file.name}: only {pct:.2%} coverage — skipping (not enough data)')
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

# ── Feature names ─────────────────────────────────────────────────────────────
TERRAIN_FEATS = ['ref','slope','aspect_cos','aspect_sin','tpi_s','tpi_l','tri','curv']
S2_FEATS_NOSWIR = ['b3','b4','b8','ndvi','ndwi','s2grad']
S2_FEATS_SWIR   = ['b11','b12','ndsi','ndsi_swir']
GEO_FEATS = ['lon','lat']


def compute_terrain_feature(name, ref_strip):
    """Compute one terrain feature from a (possibly small) DEM strip."""
    eps = 8.0  # pixel size in metres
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
    raise ValueError(f'Unknown terrain feature: {name}')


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
    """Return list of feature names that are actually available."""
    names = list(TERRAIN_FEATS)
    eps = 1e-6
    if 'B03' in s2_bands and 'B04' in s2_bands and 'B08' in s2_bands:
        names += S2_FEATS_NOSWIR
        if use_swir and 'B11' in s2_bands and 'B12' in s2_bands:
            names += S2_FEATS_SWIR
    names += GEO_FEATS
    return names


def run_gbm(hma, ref_path, s2_bands_full, T, C, H, W,
            out_path, label, use_swir, bbox, icesat2_pts):
    """Memory-efficient ICESat-2 supervised GBM for full 12500×12500 tile."""
    if out_path.exists():
        print(f'  SKIP (exists): {out_path.name}'); return
    t0 = time.time()
    swir_str = '20feat(SWIR)' if use_swir else '15feat(noSWIR)'
    print(f'\n── GBM {swir_str} + {label} ─────────────────────────────────')

    # ── Load & fill reference DEM ─────────────────────────────────────────────
    print(f'  Loading reference DEM...')
    ref = fill_nan_nearest(load_aligned(ref_path, T, C, H, W, Resampling.bilinear))
    print(f'  Reference: {ref.min():.0f}-{ref.max():.0f}m')

    # ── Filter S2 bands ───────────────────────────────────────────────────────
    s2 = dict(s2_bands_full)
    if not use_swir:
        s2.pop('B11', None); s2.pop('B12', None)

    feat_names = build_feature_names(s2, use_swir)
    print(f'  Features ({len(feat_names)}): {feat_names}')

    # ── ICESat-2 → row/col on HMA grid ───────────────────────────────────────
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

    # ── TRAINING: sample features at ICESat-2 void points ────────────────────
    # One feature at a time to stay within RAM
    print(f'  Building training matrix (one feature at a time)...')
    tr_rr = rr_all[train_mask]; tr_cc = cc_all[train_mask]
    hli = icesat2_pts['h_li'].values[train_mask].astype('float32')
    ref_at_pts = ref[tr_rr, tr_cc]
    y_train_full = hli - ref_at_pts  # target: ICESat-2 minus reference DEM

    X_cols = []
    # Grid lon/lat (compute once without large intermediate arrays)
    wmin, smin, emax, nmax = bbox
    lon_grid = (np.linspace(wmin, emax, W, dtype='float32')
                [np.newaxis, :] * np.ones(H, dtype='float32')[:, np.newaxis])
    lat_grid = (np.linspace(nmax, smin, H, dtype='float32')
                [:, np.newaxis] * np.ones(W, dtype='float32')[np.newaxis, :])

    for fn in feat_names:
        if fn in TERRAIN_FEATS:
            feat_2d = compute_terrain_feature(fn, ref)
            X_cols.append(feat_2d[tr_rr, tr_cc])
            del feat_2d; gc.collect()
        elif fn == 'lon':
            X_cols.append(lon_grid[tr_rr, tr_cc])
        elif fn == 'lat':
            X_cols.append(lat_grid[tr_rr, tr_cc])
        else:  # S2 feature
            feat_2d = compute_s2_feature(fn, s2)
            if feat_2d is not None:
                X_cols.append(feat_2d[tr_rr, tr_cc])
            else:
                X_cols.append(np.zeros(len(tr_rr), 'float32'))
        print(f'\r    feature {feat_names.index(fn)+1}/{len(feat_names)}: {fn}', end='', flush=True)
    print()

    X_train = np.stack(X_cols, axis=1)
    del X_cols; gc.collect()

    # Remove rows with NaN in features or target
    ok = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train_full)
    X_train = X_train[ok]; y_train_f = y_train_full[ok]
    files_tr = icesat2_pts['file'].values[train_mask][ok]

    # Whole-track holdout (30% files for validation)
    all_files = np.unique(files_tr)
    np.random.seed(42)
    val_f = set(all_files[np.random.permutation(len(all_files))[:max(1, len(all_files)//3)]])
    vm = np.array([f in val_f for f in files_tr])
    X_tr, y_tr = X_train[~vm], y_train_f[~vm]
    X_va, y_va = X_train[vm],  y_train_f[vm]
    print(f'  Train: {len(X_tr):,}  Val: {len(X_va):,}')

    # Train GBM
    model = HistGradientBoostingRegressor(
        max_iter=500, max_depth=7, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=42)
    model.fit(X_tr, y_tr)
    if len(X_va) > 0:
        val_mae = float(np.mean(np.abs(model.predict(X_va) - y_va)))
        print(f'  Val residual MAE: {val_mae:.2f}m')
    del X_tr, y_tr, X_va, y_va, X_train, y_train_f; gc.collect()

    # ── INFERENCE: strip-by-strip void filling ────────────────────────────────
    print(f'  Inference: strip-by-strip over {H}×{W} grid...')
    STRIP = 200   # rows per strip
    BUFFER = 30   # buffer for TPI-51 (needs 25 rows each side)
    final = hma.copy()   # start with HMA; only fill void pixels

    void_hma = ~np.isfinite(hma)
    n_strips = (H + STRIP - 1) // STRIP

    for si, start_r in enumerate(range(0, H, STRIP)):
        end_r = min(H, start_r + STRIP)
        r0 = max(0, start_r - BUFFER)
        r1 = min(H, end_r + BUFFER)
        offset = start_r - r0  # where the interior starts within the buffered strip

        # Void pixels in this strip
        void_strip = void_hma[start_r:end_r, :]
        if not void_strip.any():
            continue
        void_rows_local, void_cols = np.where(void_strip)  # relative to start_r
        n_vp = len(void_rows_local)

        # Build feature matrix for void pixels in this strip
        ref_buf = ref[r0:r1, :]  # buffered strip of reference DEM

        Xb_cols = []
        for fn in feat_names:
            if fn in TERRAIN_FEATS:
                f2d = compute_terrain_feature(fn, ref_buf)
                # rows relative to r0: void_rows_local + offset
                Xb_cols.append(f2d[void_rows_local + offset, void_cols])
                del f2d
            elif fn == 'lon':
                Xb_cols.append(lon_grid[start_r + void_rows_local, void_cols])
            elif fn == 'lat':
                Xb_cols.append(lat_grid[start_r + void_rows_local, void_cols])
            else:
                f2d = compute_s2_feature(fn, s2)
                if f2d is not None:
                    Xb_cols.append(f2d[start_r + void_rows_local, void_cols])
                else:
                    Xb_cols.append(np.zeros(n_vp, 'float32'))

        Xb = np.stack(Xb_cols, axis=1)
        del Xb_cols; gc.collect()

        # Predict correction and apply
        corrections = model.predict(Xb).astype('float32')
        ref_at_void = ref[start_r + void_rows_local, void_cols]
        filled_vals = np.clip(ref_at_void + corrections, 0, 9000)
        final[start_r + void_rows_local, void_cols] = filled_vals

        if (si + 1) % 10 == 0 or si == n_strips - 1:
            print(f'\r    strips {si+1}/{n_strips}  void-pts={int(void_hma.sum()):,}',
                  end='', flush=True)

    print(f'\r    strips {n_strips}/{n_strips}  done                    ')

    # ── Save ─────────────────────────────────────────────────────────────────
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
    print('Tile-503 void fill: DSF + GBM (Copernicus & ALOS AW3D30)')
    print('=' * 70)

    # ── 0. Load HMA ───────────────────────────────────────────────────────────
    hma, T, C, H, W, bbox = load_hma()

    # ── 1. ALOS ───────────────────────────────────────────────────────────────
    print('\n── STEP 1: ALOS AW3D30 ────────────────────────────────────────────')
    download_alos(bbox)
    align_alos(T, C, H, W)

    # ── 2. DSF ────────────────────────────────────────────────────────────────
    print('\n── STEP 2: Delta Surface Fill ──────────────────────────────────────')
    if DSF_COP.exists():
        print(f'  DSF + Copernicus already done: {DSF_COP.name}')
    else:
        run_dsf(hma, COP, T, C, H, W, DSF_COP, 'Copernicus')
    run_dsf(hma, ALOS_TIF, T, C, H, W, DSF_ALOS, 'ALOS')

    # ── 3. ICESat-2 ───────────────────────────────────────────────────────────
    print('\n── STEP 3: Load ICESat-2 ───────────────────────────────────────────')
    icesat2 = load_icesat2(bbox)
    print(f'  ICESat-2 points: {len(icesat2):,}')
    if len(icesat2) == 0:
        print('ERROR: No ICESat-2 pts found in icesat2/ folder. Exiting.')
        sys.exit(1)

    # ── 4. Sentinel-2 ─────────────────────────────────────────────────────────
    print('\n── STEP 4: Load Sentinel-2 ─────────────────────────────────────────')
    s2_all = load_s2_bands(T, C, H, W, use_swir=True)
    has_s2 = len(s2_all) > 0
    has_swir = 'B11' in s2_all and 'B12' in s2_all
    print(f'  S2 bands loaded: {sorted(s2_all.keys())}  SWIR={has_swir}')
    if not has_s2:
        print('  WARNING: No S2 data — GBM will use terrain features only (8 features)')

    # ── 5. GBM ────────────────────────────────────────────────────────────────
    print('\n── STEP 5: GBM void fill ───────────────────────────────────────────')

    # GBM-15 feat (no SWIR) + Copernicus
    run_gbm(hma, COP, s2_all, T, C, H, W,
            GBM15_COP, 'Copernicus', use_swir=False, bbox=bbox, icesat2_pts=icesat2)

    # GBM-15 feat (no SWIR) + ALOS
    run_gbm(hma, ALOS_TIF, s2_all, T, C, H, W,
            GBM15_ALOS, 'ALOS', use_swir=False, bbox=bbox, icesat2_pts=icesat2)

    # GBM-20 feat (SWIR) + Copernicus
    run_gbm(hma, COP, s2_all, T, C, H, W,
            GBM20_COP, 'Copernicus', use_swir=True, bbox=bbox, icesat2_pts=icesat2)

    # GBM-20 feat (SWIR) + ALOS
    run_gbm(hma, ALOS_TIF, s2_all, T, C, H, W,
            GBM20_ALOS, 'ALOS', use_swir=True, bbox=bbox, icesat2_pts=icesat2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('DONE. Output files:')
    for label, p in [
        ('DSF + Copernicus',    DSF_COP),
        ('DSF + ALOS',         DSF_ALOS),
        ('GBM-15 + Copernicus', GBM15_COP),
        ('GBM-15 + ALOS',      GBM15_ALOS),
        ('GBM-20 + Copernicus', GBM20_COP),
        ('GBM-20 + ALOS',      GBM20_ALOS),
    ]:
        status = f'{p.stat().st_size/1e6:.0f} MB' if p.exists() else 'NOT CREATED'
        print(f'  {label:<28} {p.name:<35} {status}')
    print(f'\nTotal: {(time.time()-t_total)/60:.1f} min')
    print('=' * 70)
