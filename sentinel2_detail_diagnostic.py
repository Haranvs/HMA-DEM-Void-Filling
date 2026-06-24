#!/usr/bin/env python3
"""
SENTINEL-2 DETAIL DIAGNOSTIC
============================
Question: Can Copernicus + Sentinel-2 features predict the terrain detail that
HMA 8m has but bilinear-upsampled Copernicus lacks?

  R = HMA_8m  -  bilinear(Copernicus 30m)     (co-registered, datum removed)

We try to predict R from features available EVERYWHERE (Copernicus terrain + S2).
Features use ONLY Copernicus + S2 (never HMA) -- because at deployment, new areas
have only those. HMA is used only as the truth to score against.

Two tests:
  1. FULL residual  -> can we reduce the bilinear error at all? (incl. bias correction)
  2. HIGH-FREQ only -> can S2 add genuine 8m fine detail? (the real SR question)

VERDICT:
  - High-freq R2 > ~0.3 and clear MAE drop  -> S2 carries detail -> SR is viable.
  - High-freq R2 ~ 0 and no MAE drop         -> no model beats bilinear here.

Run:
  cd /Users/haranvs/Downloads/IITJ
  source /Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/bin/activate
  pip install -q scikit-learn        # if not already installed
  python sentinel2_detail_diagnostic.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.ndimage import sobel, uniform_filter, gaussian_filter, distance_transform_edt
import rasterio
from rasterio.warp import reproject as rio_reproject
from rasterio.enums import Resampling

BASE = Path('/Users/haranvs/Downloads/IITJ'); AREA = BASE / 'area'
ORIG = AREA / 'Clipped_HMA.tif'
COP  = AREA / 'Copernicus_GLO30.tif'
S2 = {'B3': AREA/'S2_B3_Green.tif', 'B4': AREA/'S2_B4_Red.tif', 'B8': AREA/'S2_B8_NIR.tif'}


def load_aligned(path, T, C, H, W, res=Resampling.bilinear, nodata=None):
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(str(path)) as s:
        nd = nodata if nodata is not None else s.nodata
        rio_reproject(rasterio.band(s, 1), out, src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=C, resampling=res, src_nodata=nd, dst_nodata=np.nan)
    return out


def fill_nan_nearest(a):
    a = np.asarray(a, 'float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def main():
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.metrics import r2_score
    except ImportError:
        print('Please run:  pip install scikit-learn'); return

    # ── HMA truth (ellipsoidal) ────────────────────────────────
    with rasterio.open(str(ORIG)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        hma = s.read(1).astype('float32'); nd = s.nodata
    hma[(hma < -500) | (hma > 9000)] = np.nan
    if nd is not None: hma[hma == nd] = np.nan
    valid = np.isfinite(hma)
    print(f'Grid {H}x{W}  valid HMA pixels: {valid.sum():,} ({valid.mean():.0%})')

    # ── Bilinear Copernicus on 8m grid ─────────────────────────
    cop = load_aligned(COP, T, C, H, W, Resampling.bilinear)

    # ── Residual R = HMA - bilinearCop (remove datum/mean offset) ─
    R = hma - cop
    mean_off = float(np.nanmean(R[valid]))
    R = R - mean_off
    print(f'Datum/mean offset removed: {mean_off:.2f}m')
    print(f'Residual R: std={np.nanstd(R[valid]):.2f}m  MAE-from-zero(=bilinear err)={np.nanmean(np.abs(R[valid])):.2f}m')

    # High-frequency detail (what bilinear physically cannot contain)
    Rf = np.nan_to_num(R)
    R_hf = (R - gaussian_filter(Rf, sigma=4)).astype('float32')

    # ── Features from Copernicus + S2 ONLY ─────────────────────
    copf = fill_nan_nearest(cop)
    sx = sobel(copf, axis=1, mode='nearest') / (8 * 8.0)
    sy = sobel(copf, axis=0, mode='nearest') / (8 * 8.0)
    slope = np.degrees(np.arctan(np.hypot(sx, sy))).astype('float32')
    tpi = (copf - uniform_filter(copf, 25, mode='nearest')).astype('float32')
    tri = np.abs(copf - uniform_filter(copf, 5, mode='nearest')).astype('float32')
    dzdx = np.gradient(copf, 8.0, axis=1); dzdy = np.gradient(copf, 8.0, axis=0)
    curv = (np.gradient(dzdx, 8.0, axis=1) + np.gradient(dzdy, 8.0, axis=0)).astype('float32')

    def s2load(p):
        a = load_aligned(p, T, C, H, W, Resampling.cubic, nodata=0)
        if np.nanmax(a) > 5.0: a /= 10000.0
        a[a <= 0] = np.nan
        return fill_nan_nearest(a)
    b3, b4, b8 = s2load(S2['B3']), s2load(S2['B4']), s2load(S2['B8'])
    ndvi = ((b8 - b4) / (b8 + b4 + 1e-6)).astype('float32')
    ndsi = ((b3 - b8) / (b3 + b8 + 1e-6)).astype('float32')
    s2grad = np.hypot(sobel(b8, axis=1, mode='nearest'),
                      sobel(b8, axis=0, mode='nearest')).astype('float32')

    feats = {'cop': copf, 'slope': slope, 'tpi': tpi, 'tri': tri, 'curv': curv,
             'b3': b3, 'b4': b4, 'b8': b8, 'ndvi': ndvi, 'ndsi': ndsi, 's2grad': s2grad}

    # ── Sample valid pixels ────────────────────────────────────
    ys, xs = np.where(valid)
    rng = np.random.default_rng(42)
    n = min(200000, len(ys)); sel = rng.choice(len(ys), n, replace=False)
    ys, xs = ys[sel], xs[sel]
    X = np.column_stack([feats[k][ys, xs] for k in feats])
    y_full = R[ys, xs]; y_hf = R_hf[ys, xs]
    ok = np.isfinite(X).all(1) & np.isfinite(y_full) & np.isfinite(y_hf)
    X, y_full, y_hf = X[ok], y_full[ok], y_hf[ok]
    print(f'Samples used: {len(X):,}   features: {list(feats.keys())}')

    m = rng.random(len(X)) < 0.7  # 70/30 split

    def run(y, label):
        reg = HistGradientBoostingRegressor(max_iter=300, max_depth=8, learning_rate=0.08)
        reg.fit(X[m], y[m])
        pred = reg.predict(X[~m])
        r2 = r2_score(y[~m], pred)
        base = float(np.mean(np.abs(y[~m])))            # MAE doing nothing (=bilinear)
        after = float(np.mean(np.abs(y[~m] - pred)))    # MAE after Cop+S2 prediction
        print(f'\n  [{label}]')
        print(f'    R2 (variance explained by Cop+S2): {r2:.3f}')
        print(f'    MAE if we do nothing (= bilinear): {base:.2f} m')
        print(f'    MAE after Cop+S2 prediction:       {after:.2f} m')
        print(f'    -> improvement: {base-after:.2f} m ({(base-after)/base*100:.0f}%)')
        return r2

    print('\n=== TEST 1: FULL residual (HMA - bilinearCop) ===')
    run(y_full, 'full residual')
    print('\n=== TEST 2: HIGH-FREQUENCY detail only (true 8m structure) ===')
    hf_r2 = run(y_hf, 'high-freq detail')

    print('\n=== |correlation| of each feature with high-freq detail ===')
    for i, k in enumerate(feats):
        c = np.corrcoef(X[:, i], y_hf)[0, 1]
        print(f'    {k:8s}: {abs(c):.3f}')

    print('\n' + '=' * 60)
    print('HOW TO READ THIS:')
    print('  high-freq R2 > 0.3 and clear MAE drop -> S2 carries 8m detail -> SR VIABLE')
    print('  high-freq R2 ~ 0  and no MAE drop      -> SR CANNOT beat bilinear here')
    print('=' * 60)


if __name__ == '__main__':
    main()
