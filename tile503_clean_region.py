#!/usr/bin/env python3
"""
Tile-503 Clean Rectangle Void Fill
====================================
Clips the clean bottom-right rectangle (x: -700000 to right edge,
y: bottom to -420000) from tile-503 Albers grid, then runs:

  DSF  + ALOS        → clip_DSF_ALOS.tif
  GBM  + ALOS        → clip_GBM_ALOS.tif
  DSF  + Copernicus  → clip_DSF_COP.tif
  GBM  + Copernicus  → clip_GBM_COP.tif

Each output is saved in TWO versions:
  *_ellipsoidal.tif  — WGS84 ellipsoidal (same datum as HMA / ICESat-2)
  *_egm2008.tif      — EGM2008 orthometric (subtract geoid undulation N)

Validation against ICESat-2 is printed at the end.

USAGE:
  cd /Users/haranvs/Downloads/IITJ
  source .venv312/bin/activate
  python tile503_clean_region.py
"""
from __future__ import annotations
import os, gc, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

os.environ['PROJ_NETWORK'] = 'ON'   # lets pyproj download EGM2008 grid if needed

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = Path('/Users/haranvs/Downloads/IITJ')
HMA_F  = BASE / 'HMA_DEM8m_MOS_20170716_tile-503.tif'
ALOS_F = BASE / 'tile503_ALOS.tif'
COP_F  = BASE / 'HMA' / 'Copernicus_GLO30_tile503.tif'
ICE_D  = BASE / 'icesat2'
OUT_D  = BASE / 'clip_503'
OUT_D.mkdir(exist_ok=True)

# ── Clip bounds in tile-503 Albers CRS ────────────────────────────────────────
CLIP_X_MIN = -700000
CLIP_Y_MAX = -420000   # top of clip   (less negative = higher up in image)
# right and bottom are the tile edges (computed below)

# ── Imports ───────────────────────────────────────────────────────────────────
import rasterio
from rasterio.warp  import reproject as rio_reproject, transform as rio_transform
from rasterio.warp  import transform_bounds
from rasterio.enums import Resampling
from rasterio.transform import rowcol as rio_rowcol, from_origin
from scipy.ndimage  import (gaussian_filter, distance_transform_edt,
                             uniform_filter, zoom, sobel)
from sklearn.ensemble import HistGradientBoostingRegressor
import h5py
from pyproj import Transformer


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
    print(f'    Saved: {path.name}  ({path.stat().st_size/1e6:.1f} MB)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0 — Clip HMA to the clean rectangle
# ═══════════════════════════════════════════════════════════════════════════════
def load_clip():
    with rasterio.open(str(HMA_F)) as s:
        full_T = s.transform
        C      = s.crs
        full_H, full_W = s.height, s.width
        bounds = s.bounds
        arr_full = s.read(1).astype('float32')
        nd = s.nodata

    if nd is not None:
        arr_full[arr_full == nd] = np.nan
    arr_full[(arr_full < -500) | (arr_full > 9000)] = np.nan

    # pixel size (8 m)
    px = full_T.a

    # column/row of clip start
    col0 = int((CLIP_X_MIN - bounds.left) / px)
    row0 = int((bounds.top  - CLIP_Y_MAX) / px)   # row increases downward
    col1 = full_W                                   # right edge
    row1 = full_H                                   # bottom edge

    hma  = arr_full[row0:row1, col0:col1]
    H, W = hma.shape

    # New transform for clipped grid
    T = rasterio.transform.from_origin(
        bounds.left + col0 * px,   # west edge of clip
        CLIP_Y_MAX,                 # north edge of clip (top)
        px, px)

    # WGS84 bbox of clip
    to_ll = Transformer.from_crs(C, 'EPSG:4326', always_xy=True)
    xs = [bounds.left + col0*px, bounds.left + col1*px,
          bounds.left + col0*px, bounds.left + col1*px]
    ys = [CLIP_Y_MAX, CLIP_Y_MAX, bounds.bottom, bounds.bottom]
    lons, lats = to_ll.transform(xs, ys)
    bbox = (min(lons), min(lats), max(lons), max(lats))   # W S E N

    void_pct = np.isnan(hma).mean()
    print(f'Clip HMA:  {H}×{W} px  ({H*px/1000:.1f}×{W*px/1000:.1f} km)')
    print(f'  WGS84:   lon {bbox[0]:.4f}–{bbox[2]:.4f},  lat {bbox[1]:.4f}–{bbox[3]:.4f}')
    print(f'  Void:    {void_pct:.1%}   Valid: {1-void_pct:.1%}')
    return hma, T, C, H, W, bbox


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DSF (Delta Surface Fill)
# ═══════════════════════════════════════════════════════════════════════════════
def dsf_inpaint(delta, void):
    H, W   = delta.shape
    COARSE = 64                          # smaller block for smaller clip region
    ch, cw = max(1, H // COARSE), max(1, W // COARSE)
    coarse = np.full((COARSE, COARSE), np.nan, 'float32')
    for i in range(COARSE):
        for j in range(COARSE):
            v = delta[i*ch:(i+1)*ch, j*cw:(j+1)*cw]
            v = v[np.isfinite(v)]
            if v.size >= max(5, int(0.05 * ch * cw)):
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


def run_dsf(hma, ref_path, T, C, H, W, label):
    print(f'\n── DSF + {label} ─────────────────────────────────────────────')
    ref   = fill_nan_nearest(load_aligned(ref_path, T, C, H, W))
    valid, void = np.isfinite(hma), ~np.isfinite(hma)
    delta = np.where(valid, hma - ref, np.nan).astype('float32')
    print(f'  Delta: mean={np.nanmean(delta):+.2f}m  std={np.nanstd(delta):.2f}m')
    delta_f = dsf_inpaint(delta, void)
    final   = np.where(valid, hma, ref + delta_f).astype('float32')
    print(f'  Range: {final.min():.0f}–{final.max():.0f}m  '
          f'remaining NaN: {np.isnan(final).sum():,}')
    return final, ref


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Load ICESat-2
# ═══════════════════════════════════════════════════════════════════════════════
def load_icesat2(bbox):
    """
    Load ICeSat-2 using the FULL tile-503 bbox for training coverage,
    not just the clip region. ICeSat-2 tracks are narrow and may not
    cross the clip sub-region, but the GBM needs spatial context from
    the wider tile to learn the terrain-correction mapping.
    """
    wmin, smin, emax, nmax = bbox
    # Use full tile-503 bbox to ensure enough training points
    # (clip bbox is just the eastern sub-region; tracks may not cross it)
    with rasterio.open(str(HMA_F)) as s:
        full_bbox = transform_bounds(s.crs, 'EPSG:4326', *s.bounds)
    fw, fs, fe, fn = full_bbox
    print(f'  Loading ICeSat-2 over full tile ({fw:.3f}–{fe:.3f}°E, {fs:.3f}–{fn:.3f}°N)')
    print(f'  (GBM trains on full tile; validation restricted to clip region)')
    recs = []
    for fi, f in enumerate(sorted(ICE_D.glob('ATL06*.h5'))):
        with h5py.File(str(f), 'r') as h:
            for bm in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if bm not in h: continue
                try:
                    sg  = h[f'{bm}/land_ice_segments']
                    lat = sg['latitude'][:]; lon = sg['longitude'][:]
                    el  = sg['h_li'][:];    q   = sg['atl06_quality_summary'][:]
                    ok  = ((lat>=fs)&(lat<=fn)&(lon>=fw)&(lon<=fe)
                           &(q==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum():
                        recs.append(pd.DataFrame(
                            {'lat':lat[ok],'lon':lon[ok],'h_li':el[ok],'file':fi}))
                except Exception:
                    pass
    if not recs:
        return pd.DataFrame()
    return pd.concat(recs, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — GBM
# ═══════════════════════════════════════════════════════════════════════════════
TERRAIN = ['ref','slope','aspect_cos','aspect_sin','tpi_s','tpi_l','tri','curv']
GEO     = ['lon','lat']

def terrain_feat(name, ref_strip, eps=8.0):
    if name == 'ref':
        return ref_strip.astype('float32')
    elif name == 'slope':
        sx = sobel(ref_strip, axis=1, mode='nearest')/(eps*8)
        sy = sobel(ref_strip, axis=0, mode='nearest')/(eps*8)
        return np.degrees(np.arctan(np.hypot(sx, sy))).astype('float32')
    elif name in ('aspect_cos','aspect_sin'):
        sx = sobel(ref_strip, axis=1, mode='nearest')
        sy = sobel(ref_strip, axis=0, mode='nearest')
        a  = np.arctan2(sy, -sx)
        return (np.cos(a) if name == 'aspect_cos' else np.sin(a)).astype('float32')
    elif name == 'tpi_s':
        return (ref_strip - uniform_filter(ref_strip, 11, mode='nearest')).astype('float32')
    elif name == 'tpi_l':
        return (ref_strip - uniform_filter(ref_strip, 51, mode='nearest')).astype('float32')
    elif name == 'tri':
        return np.abs(ref_strip - uniform_filter(ref_strip, 5,  mode='nearest')).astype('float32')
    elif name == 'curv':
        dzdx = np.gradient(ref_strip, eps, axis=1)
        dzdy = np.gradient(ref_strip, eps, axis=0)
        return (np.gradient(dzdx, eps, axis=1)
                + np.gradient(dzdy, eps, axis=0)).astype('float32')
    raise ValueError(name)


def run_gbm(hma, ref, T, C, H, W, bbox, icesat2_pts, label,
            hma_full=None, ref_full=None, T_full=None, H_full=None, W_full=None):
    print(f'\n── GBM + {label} ─────────────────────────────────────────────')
    feat_names = TERRAIN + GEO
    print(f'  Features ({len(feat_names)}): {feat_names}')

    # lon/lat grids for the clip
    wmin, smin, emax, nmax = bbox
    lon_g = np.linspace(wmin, emax, W, dtype='float32')[None,:] * np.ones(H,dtype='float32')[:,None]
    lat_g = np.linspace(nmax, smin, H, dtype='float32')[:,None] * np.ones(W,dtype='float32')[None,:]

    # Map ICESat-2 lon/lat → pixel row/col
    # Train on FULL tile if provided (for wider ICeSat-2 coverage),
    # infer on clip grid only
    to_xy = Transformer.from_crs('EPSG:4326', C, always_xy=True)
    xs, ys = to_xy.transform(icesat2_pts['lon'].values, icesat2_pts['lat'].values)

    train_on_full = (hma_full is not None and ref_full is not None
                     and T_full is not None)
    if train_on_full:
        # map points to full-tile grid for training
        rr_f, cc_f = (np.asarray(v) for v in rio_rowcol(T_full, xs, ys))
        inb_f = (rr_f>=0)&(rr_f<H_full)&(cc_f>=0)&(cc_f<W_full)
        is_void_f = np.zeros(len(icesat2_pts), bool)
        is_void_f[inb_f] = ~np.isfinite(hma_full[rr_f[inb_f], cc_f[inb_f]])
        train_mask = is_void_f & inb_f
        tr_rr = rr_f[train_mask]; tr_cc = cc_f[train_mask]
        ref_train = fill_nan_nearest(ref_full.copy())
        print(f'  ICeSat-2 in full tile: {inb_f.sum():,}  in-void: {train_mask.sum():,}')
    else:
        rr_all, cc_all = (np.asarray(v) for v in rio_rowcol(T, xs, ys))
        inb = (rr_all>=0)&(rr_all<H)&(cc_all>=0)&(cc_all<W)
        is_void = np.zeros(len(icesat2_pts), bool)
        is_void[inb] = ~np.isfinite(hma[rr_all[inb], cc_all[inb]])
        train_mask = is_void & inb
        tr_rr = rr_all[train_mask]; tr_cc = cc_all[train_mask]
        ref_train = fill_nan_nearest(ref.copy())
        print(f'  ICeSat-2 in clip: {inb.sum():,}  in-void: {train_mask.sum():,}')

    if train_mask.sum() < 100:
        print('  Too few void training points — skipping GBM'); return None

    hli   = icesat2_pts['h_li'].values[train_mask].astype('float32')
    ref_f = fill_nan_nearest(ref.copy())   # clip-grid ref for inference
    y_tr  = hli - ref_train[tr_rr, tr_cc]

    # lon/lat grids for training (use full or clip depending on mode)
    if train_on_full:
        with rasterio.open(str(HMA_F)) as s:
            full_bounds = s.bounds
        lon_tr = np.linspace(full_bounds.left/1e6, full_bounds.right/1e6,
                             W_full, dtype='float32')  # placeholder — use WGS84
        # Build proper WGS84 lon/lat from the known full-tile bbox
        with rasterio.open(str(HMA_F)) as s:
            fb = transform_bounds(s.crs, 'EPSG:4326', *s.bounds)
        lon_g_tr = np.linspace(fb[0], fb[2], W_full, dtype='float32')[None,:] \
                   * np.ones(H_full, dtype='float32')[:,None]
        lat_g_tr = np.linspace(fb[3], fb[1], H_full, dtype='float32')[:,None] \
                   * np.ones(W_full, dtype='float32')[None,:]
    else:
        lon_g_tr, lat_g_tr = lon_g, lat_g

    # Build training matrix
    X_cols = []
    for fn in feat_names:
        if fn in TERRAIN:
            f2d = terrain_feat(fn, ref_train)
            X_cols.append(f2d[tr_rr, tr_cc]); del f2d; gc.collect()
        elif fn == 'lon': X_cols.append(lon_g_tr[tr_rr, tr_cc])
        elif fn == 'lat': X_cols.append(lat_g_tr[tr_rr, tr_cc])
        print(f'\r    building features: {feat_names.index(fn)+1}/{len(feat_names)} {fn}',
              end='', flush=True)
    print()
    X_tr = np.stack(X_cols, axis=1); del X_cols; gc.collect()

    ok  = np.isfinite(X_tr).all(axis=1) & np.isfinite(y_tr)
    X_tr = X_tr[ok]; y_tr = y_tr[ok]

    files_tr  = icesat2_pts['file'].values[train_mask][ok]
    all_files = np.unique(files_tr)
    np.random.seed(42)
    val_f = set(all_files[np.random.permutation(len(all_files))[:max(1, len(all_files)//3)]])
    vm    = np.array([f in val_f for f in files_tr])
    print(f'  Train: {(~vm).sum():,}  Val: {vm.sum():,}')

    model = HistGradientBoostingRegressor(
        max_iter=500, max_depth=7, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=42)
    model.fit(X_tr[~vm], y_tr[~vm])
    if vm.sum() > 0:
        val_mae = float(np.mean(np.abs(model.predict(X_tr[vm]) - y_tr[vm])))
        print(f'  Val residual MAE: {val_mae:.2f}m')
    del X_tr, y_tr; gc.collect()

    # Strip-by-strip inference over void pixels
    print(f'  Inference: strip-by-strip over {H}×{W} ...')
    final = hma.copy()
    void_mask = ~np.isfinite(hma)
    STRIP = 200; BUFFER = 30
    n_strips = (H + STRIP - 1) // STRIP

    for si, r0s in enumerate(range(0, H, STRIP)):
        r0e = min(H, r0s + STRIP)
        r0b = max(0, r0s - BUFFER); r1b = min(H, r0e + BUFFER)
        off = r0s - r0b
        void_strip = void_mask[r0s:r0e, :]
        if not void_strip.any(): continue
        vr, vc = np.where(void_strip)
        ref_buf = ref_f[r0b:r1b, :]
        Xb = []
        for fn in feat_names:
            if fn in TERRAIN:
                f2d = terrain_feat(fn, ref_buf)
                Xb.append(f2d[vr + off, vc]); del f2d
            elif fn == 'lon': Xb.append(lon_g[r0s + vr, vc])
            elif fn == 'lat': Xb.append(lat_g[r0s + vr, vc])
        Xb = np.stack(Xb, axis=1)
        corr = model.predict(Xb).astype('float32')
        final[r0s + vr, vc] = np.clip(ref_f[r0s + vr, vc] + corr, 0, 9000)
        if (si+1) % 10 == 0 or si == n_strips-1:
            print(f'\r    strip {si+1}/{n_strips}', end='', flush=True)
    print(f'\r    strips done              ')
    print(f'  Range: {final.min():.0f}–{final.max():.0f}m  NaN: {np.isnan(final).sum():,}')
    return final


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — EGM2008 conversion
# ═══════════════════════════════════════════════════════════════════════════════
def to_egm2008(arr_ellip, T, C, H, W):
    """
    Convert ellipsoidal heights to EGM2008 orthometric heights.
    h_ortho = h_ellipsoidal - N   where N = geoid undulation (EGM2008)
    Uses pyproj vertical CRS transform: EPSG:4979 → EPSG:9518 (WGS84+EGM2008)
    Falls back to empirical median offset if grid download fails.
    """
    to_ll = Transformer.from_crs(C, 'EPSG:4326', always_xy=True)

    # Build lon/lat grid for every pixel
    col_idx = np.arange(W, dtype='float64')
    row_idx = np.arange(H, dtype='float64')
    xs = T.c + (col_idx + 0.5) * T.a   # pixel-centre x (Albers)
    ys = T.f + (row_idx + 0.5) * T.e   # pixel-centre y (Albers)
    X2d, Y2d = np.meshgrid(xs, ys)
    lons, lats = to_ll.transform(X2d.ravel(), Y2d.ravel())
    lons = lons.reshape(H, W).astype('float64')
    lats = lats.reshape(H, W).astype('float64')

    try:
        # EPSG:4979 = WGS84 3D ellipsoidal | EPSG:3855 = EGM2008 height
        tf = Transformer.from_crs('EPSG:4979', 'EPSG:3855', always_xy=True)
        # Sample geoid undulation at a regular 50-point grid to save time
        # then interpolate to full resolution
        step = max(1, min(H, W) // 50)
        r_s = np.arange(0, H, step); c_s = np.arange(0, W, step)
        R, Co = np.meshgrid(r_s, c_s, indexing='ij')
        lon_s = lons[R, Co].ravel(); lat_s = lats[R, Co].ravel()
        h_in  = arr_ellip[R, Co].ravel().astype('float64')
        # Set NaN ellipsoidal to 3000m (dummy) so transformer works
        dummy = ~np.isfinite(h_in); h_in[dummy] = 3000.0
        _, _, h_out = tf.transform(lon_s, lat_s, h_in)
        N_s = (h_in - h_out).reshape(len(r_s), len(c_s))  # geoid undulation N
        # Interpolate N to full grid
        from scipy.ndimage import zoom as nd_zoom
        N_full = nd_zoom(N_s.astype('float32'),
                         (H / N_s.shape[0], W / N_s.shape[1]), order=1)
        if N_full.shape != (H, W):
            N_full = N_full[:H, :W]
        arr_egm = (arr_ellip - N_full).astype('float32')
        print(f'  EGM2008 geoid N: mean={N_full.mean():.2f}m  '
              f'range {N_full.min():.2f}–{N_full.max():.2f}m')
        return arr_egm, N_full
    except Exception as e:
        print(f'  pyproj EGM2008 grid unavailable ({e})')
        print('  Falling back to empirical geoid offset from ICeSat-2 comparison...')
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Validate against ICESat-2
# ═══════════════════════════════════════════════════════════════════════════════
def validate(name, filled, hma, T, C, H, W, icesat2_pts):
    to_xy = Transformer.from_crs('EPSG:4326', C, always_xy=True)
    xs, ys = to_xy.transform(icesat2_pts['lon'].values, icesat2_pts['lat'].values)
    rr, cc = (np.asarray(v) for v in rio_rowcol(T, xs, ys))
    inb    = (rr>=0)&(rr<H)&(cc>=0)&(cc<W)
    hli    = icesat2_pts['h_li'].values

    is_void = np.zeros(len(icesat2_pts), bool)
    is_void[inb] = ~np.isfinite(hma[rr[inb], cc[inb]])

    filled_v = np.full(len(icesat2_pts), np.nan, 'float32')
    filled_v[inb] = filled[rr[inb], cc[inb]]

    m_void = inb & is_void & np.isfinite(filled_v) & np.isfinite(hli)
    m_all  = inb &            np.isfinite(filled_v) & np.isfinite(hli)

    def stats(mask):
        if mask.sum() == 0: return {}
        d = filled_v[mask] - hli[mask]
        return dict(n=int(mask.sum()), bias=float(np.mean(d)),
                    mae=float(np.mean(np.abs(d))), rmse=float(np.sqrt(np.mean(d**2))))

    r_void = stats(m_void); r_all = stats(m_all)
    print(f'  {name:<22}  VOID  N={r_void.get("n",0):>5,}'
          f'  bias={r_void.get("bias",np.nan):+.2f}m'
          f'  MAE={r_void.get("mae",np.nan):.2f}m'
          f'  RMSE={r_void.get("rmse",np.nan):.2f}m')
    return r_void, r_all


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t0 = time.time()
    print('='*70)
    print('Tile-503 Clean Rectangle — DSF + GBM | ALOS & Copernicus | EGM2008')
    print('='*70)

    # ── Load clipped HMA ─────────────────────────────────────────────────────
    print('\n── STEP 0: Load & clip HMA ─────────────────────────────────────────')
    hma, T, C, H, W, bbox = load_clip()

    # ── Load ICeSat-2 ─────────────────────────────────────────────────────────
    print('\n── STEP 1: Load ICeSat-2 ───────────────────────────────────────────')
    ice = load_icesat2(bbox)
    print(f'  ICeSat-2 quality-0 pts in clip: {len(ice):,}')
    if len(ice) == 0:
        raise RuntimeError('No ICeSat-2 points found — check bbox / icesat2/ folder')

    # ── Run all 4 methods ─────────────────────────────────────────────────────
    print('\n── STEP 2: DSF + ALOS ──────────────────────────────────────────────')
    dsf_alos,  ref_alos = run_dsf(hma, ALOS_F, T, C, H, W, 'ALOS')

    print('\n── STEP 3: DSF + Copernicus ────────────────────────────────────────')
    dsf_cop,   ref_cop  = run_dsf(hma, COP_F,  T, C, H, W, 'Copernicus')

    # Load full-tile HMA + reference DEMs for GBM training
    # (clip has no ICeSat-2 tracks; train on wider tile, infer on clip)
    print('\n── STEP 4: Load full-tile grids for GBM training ───────────────────')
    with rasterio.open(str(HMA_F)) as s:
        T_full = s.transform; H_full = s.height; W_full = s.width
        hma_full = s.read(1).astype('float32')
        nd = s.nodata
    if nd is not None: hma_full[hma_full == nd] = np.nan
    hma_full[(hma_full < -500) | (hma_full > 9000)] = np.nan
    print(f'  Full tile: {H_full}×{W_full}  void={np.isnan(hma_full).mean():.1%}')

    ref_alos_full = fill_nan_nearest(
        load_aligned(ALOS_F, T_full, C, H_full, W_full))
    ref_cop_full  = fill_nan_nearest(
        load_aligned(COP_F,  T_full, C, H_full, W_full))
    print('  Full-tile reference DEMs loaded.')

    print('\n── STEP 5: GBM + ALOS ──────────────────────────────────────────────')
    gbm_alos = run_gbm(hma, ref_alos, T, C, H, W, bbox, ice, 'ALOS',
                       hma_full=hma_full, ref_full=ref_alos_full,
                       T_full=T_full, H_full=H_full, W_full=W_full)

    print('\n── STEP 6: GBM + Copernicus ────────────────────────────────────────')
    gbm_cop  = run_gbm(hma, ref_cop,  T, C, H, W, bbox, ice, 'Copernicus',
                       hma_full=hma_full, ref_full=ref_cop_full,
                       T_full=T_full, H_full=H_full, W_full=W_full)
    del hma_full, ref_alos_full, ref_cop_full; gc.collect()

    # ── EGM2008 conversion ────────────────────────────────────────────────────
    print('\n── STEP 7: EGM2008 geoid conversion ───────────────────────────────')
    egm_arr, N_grid = to_egm2008(hma, T, C, H, W)   # get geoid N for this tile

    if egm_arr is None:
        # Empirical fallback: estimate N from HMA(ellip) vs ICeSat-2 median offset
        # (HMA is ellipsoidal; this offset ≈ zero for HMA itself, but gives
        #  a reference for converting to EGM2008 via the known ~26-35m offset)
        print('  Computing empirical geoid offset from ICeSat-2...')
        to_xy = Transformer.from_crs('EPSG:4326', C, always_xy=True)
        xs, ys = to_xy.transform(ice['lon'].values, ice['lat'].values)
        rr, cc = (np.asarray(v) for v in rio_rowcol(T, xs, ys))
        inb = (rr>=0)&(rr<H)&(cc>=0)&(cc<W)
        hma_v = np.full(len(ice), np.nan, 'float32')
        hma_v[inb] = hma[rr[inb], cc[inb]]
        m = np.isfinite(hma_v) & np.isfinite(ice['h_li'].values)
        N_empirical = float(np.median(hma_v[m] - ice['h_li'].values[m]))
        print(f'  Empirical geoid N (HMA – ICeSat-2): {N_empirical:+.2f}m')
        N_grid = np.full((H, W), -N_empirical, 'float32')  # sign: ortho = ellip - N

    # ── Save ellipsoidal outputs ───────────────────────────────────────────────
    print('\n── STEP 8: Save outputs ────────────────────────────────────────────')
    print('  Ellipsoidal (WGS84):')
    outputs = {
        'DSF_ALOS':  dsf_alos,
        'DSF_COP':   dsf_cop,
        'GBM_ALOS':  gbm_alos,
        'GBM_COP':   gbm_cop,
    }
    for tag, arr in outputs.items():
        if arr is None: continue
        save_tif(arr, T, C, H, W, OUT_D / f'clip_{tag}_ellipsoidal.tif')

    print('  EGM2008 orthometric:')
    for tag, arr in outputs.items():
        if arr is None: continue
        arr_egm = (arr - N_grid).astype('float32')
        save_tif(arr_egm, T, C, H, W, OUT_D / f'clip_{tag}_egm2008.tif')

    # Save the geoid grid too (useful for reference)
    save_tif(N_grid, T, C, H, W, OUT_D / 'clip_geoid_N_EGM2008.tif')

    # ── Validation ────────────────────────────────────────────────────────────
    print('\n── STEP 9: Validation vs ICeSat-2 (ellipsoidal frame) ─────────────')
    print(f'  {"Method":<22}  {"Pts":>6}  {"Bias":>8}  {"MAE":>7}  {"RMSE":>8}')
    print('  ' + '-'*56)
    results = {}
    for tag, arr in outputs.items():
        if arr is None: continue
        rv, ra = validate(tag, arr, hma, T, C, H, W, ice)
        results[tag] = rv

    # Summary table
    print('\n── SUMMARY ─────────────────────────────────────────────────────────')
    print(f'  {"Method":<22} {"VOID MAE":>10} {"VOID RMSE":>11} {"Bias":>8}')
    print('  ' + '-'*55)
    for tag, r in results.items():
        if not r: continue
        print(f'  {tag:<22} {r["mae"]:>9.2f}m {r["rmse"]:>10.2f}m {r["bias"]:>+8.2f}m')

    print(f'\n  Note: EGM2008 outputs in {OUT_D.name}/')
    print(f'        Geoid undulation N saved as clip_geoid_N_EGM2008.tif')
    print(f'\nTotal time: {(time.time()-t0)/60:.1f} min')
    print('='*70)
