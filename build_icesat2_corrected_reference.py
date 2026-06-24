#!/usr/bin/env python3
"""
Build an ICESat-2-corrected HMA reference DEM for training.

Concept:
  residual(x,y) = ICESat2_orthometric - HMA(x,y)   at laser points
  correction_surface = smooth spatial interpolation of residuals
  corrected_reference = HMA_filled + correction_surface

Honesty guardrail: the correction is FIT on 70% of ICESat-2 points and
EVALUATED on a held-out 30%. If the corrected reference beats the raw HMA
on held-out points, the approach is validated and worth training on.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source <venv-with-torch-not-needed>/bin/activate   # only needs numpy/scipy/rasterio/h5py
    python build_icesat2_corrected_reference.py
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
import rasterio
from rasterio.warp import transform_bounds
import h5py
import pandas as pd
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

BASE = Path('/Users/haranvs/Downloads/IITJ')
AREA = BASE / 'area'
ICE  = BASE / 'icesat2'
ORIG = AREA / 'Clipped_HMA.tif'

OUT_REF  = BASE / 'HMA_8m_ICESat2_corrected_reference.tif'
OUT_CORR = BASE / 'icesat2_correction_surface.tif'
OUT_JSON = BASE / 'icesat2_corrected_reference_report.json'

SEED = 42
COARSE = 150          # coarse grid cells per axis for the smooth surface
SMOOTH_SIGMA = 2.5    # Gaussian smoothing (in coarse cells)


def fill_nan_nearest(a):
    a = np.asarray(a, dtype='float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def metrics(pred, truth, label):
    m = np.isfinite(pred) & np.isfinite(truth)
    if m.sum() < 10:
        print(f'  {label}: n<10'); return None
    e = pred[m].astype('float64') - truth[m].astype('float64')
    r = dict(n=int(m.sum()), mae=float(np.mean(np.abs(e))),
             rmse=float(np.sqrt(np.mean(e**2))), bias=float(np.mean(e)),
             p95=float(np.percentile(np.abs(e), 95)))
    print(f'  {label} (n={r["n"]:,}): MAE={r["mae"]:.2f}m  RMSE={r["rmse"]:.2f}m  '
          f'Bias={r["bias"]:.2f}m  P95={r["p95"]:.2f}m')
    return r


def main():
    t0 = time.time()
    # ── Load HMA ───────────────────────────────────────────────
    with rasterio.open(str(ORIG)) as src:
        T, C, H, W = src.transform, src.crs, src.height, src.width
        profile = src.profile.copy()
        orig = src.read(1).astype('float32')
        nd = src.nodata
    orig[(orig < -500) | (orig > 9000)] = np.nan
    if nd is not None: orig[orig == nd] = np.nan
    orig_valid = np.isfinite(orig)
    hma_filled = fill_nan_nearest(orig)
    bounds = transform_bounds(C, 'EPSG:4326', *rasterio.open(str(ORIG)).bounds)
    w_min, s_min, e_max, n_max = bounds
    print(f'Grid {H}x{W}  void {1-orig_valid.mean():.0%}')

    # ── Load ICESat-2 points ───────────────────────────────────
    recs = []
    for f in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(f), 'r') as h:
            for beam in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if beam not in h: continue
                try:
                    seg = h[f'{beam}/land_ice_segments']
                    lat = seg['latitude'][:]; lon = seg['longitude'][:]
                    el = seg['h_li'][:]; ql = seg['atl06_quality_summary'][:]
                    ok = ((lat>=s_min)&(lat<=n_max)&(lon>=w_min)&(lon<=e_max)&
                          (ql==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum() > 0:
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
                except Exception: pass
    pts = pd.concat(recs, ignore_index=True)
    print(f'ICESat-2 quality-0 points: {len(pts):,}')

    # Geoid correction (EGM2008 ~ -42m here; matches v1 pipeline)
    known = np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],[32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N = LinearNDInterpolator(known[:,:2], known[:,2])(np.column_stack([pts['lat'],pts['lon']]))
    N = np.where(np.isfinite(N), N, -41.9)
    pts['h_ref'] = pts['h_li'].values - N    # orthometric

    # ── Sample HMA at points (only valid pixels) ───────────────
    tr = Transformer.from_crs('EPSG:4326', C.to_wkt(), always_xy=True)
    xs, ys = tr.transform(pts['lon'].values, pts['lat'].values)
    rows, cols = rasterio.transform.rowcol(T, xs, ys)
    rows = np.asarray(rows); cols = np.asarray(cols)
    inb = (rows>=0)&(rows<H)&(cols>=0)&(cols<W)
    pts = pts[inb].reset_index(drop=True)
    rows, cols, xs, ys = rows[inb], cols[inb], np.asarray(xs)[inb], np.asarray(ys)[inb]
    hma_at = hma_filled[rows, cols]
    on_valid = orig_valid[rows, cols]
    pts['hma'] = hma_at
    pts['xs'] = xs; pts['ys'] = ys
    pts['residual'] = pts['h_ref'].values - hma_at   # what to ADD to HMA

    # Robust outlier filter on residual
    med = np.median(pts['residual']); mad = np.median(np.abs(pts['residual']-med)) + 1e-6
    good = np.abs(pts['residual']-med) < 5*1.4826*mad
    pts = pts[good].reset_index(drop=True)
    rows, cols = rows[good.values], cols[good.values]
    on_valid = on_valid[good.values]
    print(f'After outlier filter: {len(pts):,} points  '
          f'(residual median {med:.1f}m, robust-std {1.4826*mad:.1f}m)')

    # ── 70/30 split ────────────────────────────────────────────
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pts))
    n_fit = int(0.7*len(pts))
    fit_i, val_i = idx[:n_fit], idx[n_fit:]
    print(f'Fit points: {len(fit_i):,}   Held-out val points: {len(val_i):,}')

    # ── Build smooth correction surface (coarse grid) ──────────
    xmin, xmax = T.c, T.c + W*T.a
    ymax, ymin = T.f, T.f + H*T.e   # T.e negative
    def to_cell(x, y):
        cx = np.clip(((x - xmin)/(xmax - xmin)*COARSE).astype(int), 0, COARSE-1)
        cy = np.clip(((ymax - y)/(ymax - ymin)*COARSE).astype(int), 0, COARSE-1)
        return cy, cx

    fit = pts.iloc[fit_i]
    cy, cx = to_cell(fit['xs'].values, fit['ys'].values)
    acc = np.zeros((COARSE, COARSE)); cnt = np.zeros((COARSE, COARSE))
    np.add.at(acc, (cy, cx), fit['residual'].values)
    np.add.at(cnt, (cy, cx), 1.0)
    coarse = np.where(cnt > 0, acc/np.maximum(cnt,1), np.nan).astype('float32')

    # fill empty coarse cells with nearest, then smooth
    coarse_filled = fill_nan_nearest(coarse)
    coarse_smooth = gaussian_filter(coarse_filled, sigma=SMOOTH_SIGMA)

    # upsample coarse surface to full grid (bilinear via map_coordinates)
    from scipy.ndimage import zoom
    corr_full = zoom(coarse_smooth, (H/COARSE, W/COARSE), order=1).astype('float32')
    corr_full = corr_full[:H, :W]
    if corr_full.shape != (H, W):
        tmp = np.full((H, W), float(np.nanmean(coarse_smooth)), dtype='float32')
        hh = min(H, corr_full.shape[0]); ww = min(W, corr_full.shape[1])
        tmp[:hh,:ww] = corr_full[:hh,:ww]; corr_full = tmp
    print(f'Correction surface: range {corr_full.min():.1f}..{corr_full.max():.1f}m  '
          f'mean {corr_full.mean():.1f}m')

    corrected_ref = (hma_filled + corr_full).astype('float32')

    # ── Evaluate on HELD-OUT points ────────────────────────────
    val = pts.iloc[val_i]
    vr, vc = rows[val_i], cols[val_i]
    href_val = val['h_ref'].values
    raw_val  = hma_filled[vr, vc]
    corr_val = corrected_ref[vr, vc]
    is_void_val = ~orig_valid[vr, vc]

    print('\n=== HELD-OUT validation (30% of ICESat-2, never used to fit) ===')
    print('  Raw HMA vs ICESat-2:')
    raw_all = metrics(raw_val, href_val, '    raw ALL')
    raw_void= metrics(raw_val[is_void_val], href_val[is_void_val], '    raw VOID')
    raw_nv  = metrics(raw_val[~is_void_val], href_val[~is_void_val], '    raw NON-VOID')
    print('  ICESat-2-corrected reference vs ICESat-2:')
    cor_all = metrics(corr_val, href_val, '    corrected ALL')
    cor_void= metrics(corr_val[is_void_val], href_val[is_void_val], '    corrected VOID')
    cor_nv  = metrics(corr_val[~is_void_val], href_val[~is_void_val], '    corrected NON-VOID')

    # ── Save ───────────────────────────────────────────────────
    prof = profile.copy()
    prof.update(dtype='float32', count=1, nodata=np.nan, compress='deflate', predictor=3)
    for k in ['_FillValue','missing_value']: prof.pop(k, None)
    with rasterio.open(str(OUT_REF), 'w', **prof) as dst: dst.write(corrected_ref, 1)
    with rasterio.open(str(OUT_CORR), 'w', **prof) as dst: dst.write(corr_full, 1)

    report = dict(n_points=int(len(pts)), n_fit=int(len(fit_i)), n_val=int(len(val_i)),
                  correction_mean=float(corr_full.mean()),
                  heldout=dict(raw=dict(all=raw_all, void=raw_void, nonvoid=raw_nv),
                               corrected=dict(all=cor_all, void=cor_void, nonvoid=cor_nv)))
    with open(str(OUT_JSON),'w') as f: json.dump(report, f, indent=2, default=str)

    print('\n'+'='*64)
    print('VERDICT (held-out ICESat-2 points)')
    print('='*64)
    if raw_all and cor_all:
        print(f'  ALL  MAE: raw {raw_all["mae"]:.2f}m -> corrected {cor_all["mae"]:.2f}m')
    if raw_void and cor_void:
        print(f'  VOID MAE: raw {raw_void["mae"]:.2f}m -> corrected {cor_void["mae"]:.2f}m')
    print(f'\nSaved corrected reference: {OUT_REF}')
    print(f'Saved correction surface:  {OUT_CORR}')
    print(f'Time: {(time.time()-t0):.0f}s')


if __name__ == '__main__':
    main()
