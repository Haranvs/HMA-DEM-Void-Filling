#!/usr/bin/env python3
"""
DELTA SURFACE FILL (DSF) for HMA 8m voids
=========================================
The established DEM void-filling method (Grohman et al., used for SRTM/NASADEM).

Idea: don't paste Copernicus into voids raw (it has a ~16-21 m datum/bias offset
vs HMA). Instead:
    delta = HMA - bilinear(Copernicus)          # known where HMA is valid
    delta_voids = smooth interpolation of delta into the holes (honors boundaries)
    fill = bilinear(Copernicus) + delta_voids   # Copernicus texture + HMA local datum
    final = HMA where valid, else fill

This removes Copernicus's local offset by anchoring to the HMA surrounding each void.

Validation: INDEPENDENT against ICESat-2 (the fill uses only HMA+Copernicus, never
ICESat-2 -> no circularity). HMA & fill are ELLIPSOIDAL, so compared to ICESat-2 h_li
directly (no geoid). Copernicus (EGM2008) is co-registered for a fair baseline.

Runs on Mac (numpy/scipy/rasterio/h5py) in ~2-3 min. No GPU.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source /Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/bin/activate
    python build_delta_surface_fill.py
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
import rasterio
from rasterio.warp import reproject as rio_reproject, transform_bounds
from rasterio.enums import Resampling
import h5py, pandas as pd

BASE = Path('/Users/haranvs/Downloads/IITJ'); AREA = BASE / 'area'; ICE = BASE / 'icesat2'
ORIG = AREA / 'Clipped_HMA.tif'
COP  = AREA / 'Copernicus_GLO30.tif'
FFILL = AREA / 'HMA_8m_FeatureFused_Filled.tif'   # optional, for comparison

OUT_DEM  = BASE / 'HMA_8m_DeltaSurfaceFill_complete.tif'
OUT_FILL = BASE / 'HMA_8m_DSF_fillonly.tif'
OUT_JSON = BASE / 'delta_surface_fill_report.json'

DIFFUSION_ITERS = 60      # smoothing iterations for delta inpainting
DIFFUSION_SIGMA = 4.0     # gaussian sigma per iteration (pixels)


def fill_nan_nearest(a):
    a = np.asarray(a, 'float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def load_aligned(path, T, C, H, W, res=Resampling.bilinear, nodata=None):
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(str(path)) as s:
        nd = nodata if nodata is not None else s.nodata
        rio_reproject(rasterio.band(s, 1), out, src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=C, resampling=res, src_nodata=nd, dst_nodata=np.nan)
    return out


def delta_surface_inpaint(delta, void, iters, sigma):
    """SMOOTH regional-bias surface of delta (robust, big-void safe).

    Instead of diffusing the noisy full-res delta (which explodes in large voids),
    build a coarse block-MEDIAN bias surface, fill empty coarse cells by nearest,
    heavily smooth, and upsample. This captures only the slow datum/bias field —
    Copernicus then supplies the terrain texture.
    """
    from scipy.ndimage import zoom
    H, W = delta.shape
    COARSE = 100                              # ~430 m cells over the AREA
    ch, cw = H // COARSE, W // COARSE
    coarse = np.full((COARSE, COARSE), np.nan, 'float32')
    for i in range(COARSE):
        for j in range(COARSE):
            block = delta[i*ch:(i+1)*ch, j*cw:(j+1)*cw]
            v = block[np.isfinite(block)]
            if v.size >= max(10, 0.05*block.size):   # need enough valid pixels
                coarse[i, j] = np.median(v)          # robust to outliers
    coarse = fill_nan_nearest(coarse)
    coarse = gaussian_filter(coarse, sigma=3.0)      # heavy smooth -> regional bias only
    up = zoom(coarse, (H/COARSE, W/COARSE), order=1).astype('float32')
    if up.shape != (H, W):
        tmp = np.full((H, W), float(np.nanmean(coarse)), 'float32')
        hh, ww = min(H, up.shape[0]), min(W, up.shape[1]); tmp[:hh,:ww] = up[:hh,:ww]; up = tmp
    out = delta.copy()
    out[void] = up[void]                              # voids get the smooth bias surface
    return out


def sample(path_or_arr, lons, lats, T=None, C=None):
    """Sample a raster file OR an in-memory array (with T,C) at lon/lat."""
    if isinstance(path_or_arr, (str, Path)):
        with rasterio.open(str(path_or_arr)) as src:
            arr = src.read(1); T = src.transform; C = src.crs; nd = src.nodata
    else:
        arr = path_or_arr; nd = None
    vals = np.full(len(lons), np.nan, 'float32')
    # Use rasterio.warp.transform — reliable for unnamed Albers WKT (pyproj
    # always_xy=True is not trustworthy for this CRS and causes ~1000m errors)
    from rasterio.warp import transform as rio_transform
    xs, ys = rio_transform('EPSG:4326', C, list(lons), list(lats))
    xs, ys = np.asarray(xs), np.asarray(ys)
    rr, cc = rasterio.transform.rowcol(T, xs, ys); rr = np.asarray(rr); cc = np.asarray(cc)
    ok = (rr >= 0) & (rr < arr.shape[0]) & (cc >= 0) & (cc < arr.shape[1])
    if ok.any():
        vals[ok] = arr[rr[ok], cc[ok]]
        if nd is not None: vals[vals == nd] = np.nan
    return vals


def stats(pred, truth, coreg=False):
    m = np.isfinite(pred) & np.isfinite(truth)
    if m.sum() < 10: return None
    e = pred[m].astype('float64') - truth[m].astype('float64')
    bias = float(np.mean(e))
    if coreg: e = e - bias
    return dict(n=int(m.sum()), bias=bias, mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))), p95=float(np.percentile(np.abs(e), 95)))


def main():
    t0 = time.time()
    # ── Load HMA (ellipsoidal, voids) ──────────────────────────
    with rasterio.open(str(ORIG)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        profile = s.profile.copy()
        hma = s.read(1).astype('float32'); nd = s.nodata
    hma[(hma < -500) | (hma > 9000)] = np.nan
    if nd is not None: hma[hma == nd] = np.nan
    valid = np.isfinite(hma)
    void = ~valid
    print(f'Grid {H}x{W}  void {void.mean():.0%}')

    # ── Copernicus -> 8m grid (bilinear) ───────────────────────
    cop = fill_nan_nearest(load_aligned(COP, T, C, H, W, Resampling.bilinear))
    print(f'Copernicus aligned. range {np.nanmin(cop):.0f}-{np.nanmax(cop):.0f}m')

    # ── Delta Surface Fill ─────────────────────────────────────
    delta = np.where(valid, hma - cop, np.nan).astype('float32')
    print(f'Delta (HMA-Cop) over valid: mean={np.nanmean(delta):.2f}m std={np.nanstd(delta):.2f}m')
    print(f'Inpainting delta into voids ({DIFFUSION_ITERS} iters, sigma={DIFFUSION_SIGMA})...')
    delta_filled = delta_surface_inpaint(delta, void, DIFFUSION_ITERS, DIFFUSION_SIGMA)

    fill = cop + delta_filled
    final = np.where(valid, hma, fill).astype('float32')
    print(f'DSF fill range {np.nanmin(fill):.0f}-{np.nanmax(fill):.0f}m  '
          f'final range {np.nanmin(final):.0f}-{np.nanmax(final):.0f}m')

    # ── Save ───────────────────────────────────────────────────
    prof = profile.copy()
    prof.update(dtype='float32', count=1, nodata=np.nan, compress='deflate', predictor=3)
    for k in ['_FillValue', 'missing_value']: prof.pop(k, None)
    with rasterio.open(str(OUT_DEM), 'w', **prof) as d:  d.write(final, 1)
    with rasterio.open(str(OUT_FILL), 'w', **prof) as d: d.write(fill, 1)
    print(f'Saved: {OUT_DEM.name}, {OUT_FILL.name}')

    # ── ICESat-2 validation (independent, ellipsoidal, void pixels) ──
    b = transform_bounds(C, 'EPSG:4326', *rasterio.open(str(ORIG)).bounds)
    wmin, smin, emax, nmax = b
    recs = []
    for f in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(f), 'r') as h:
            for bm in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if bm not in h: continue
                try:
                    sg = h[f'{bm}/land_ice_segments']
                    lat = sg['latitude'][:]; lon = sg['longitude'][:]
                    el = sg['h_li'][:]; q = sg['atl06_quality_summary'][:]
                    ok = ((lat>=smin)&(lat<=nmax)&(lon>=wmin)&(lon<=emax)&
                          (q==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum()>0:
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
                except Exception: pass
    pts = pd.concat(recs, ignore_index=True)
    lon = pts['lon'].values; lat = pts['lat'].values; hli = pts['h_li'].values
    print(f'\nICESat-2 quality-0 points: {len(pts):,} (ellipsoidal, no geoid)')

    hma_s   = sample(ORIG, lon, lat)
    hma_s[(hma_s < -500) | (hma_s > 9000)] = np.nan
    is_void = ~np.isfinite(hma_s)
    fill_s  = sample(fill, lon, lat, T, C)
    cop_s   = sample(COP, lon, lat)
    ff_s    = sample(FFILL, lon, lat) if FFILL.exists() else np.full(len(pts), np.nan, 'float32')

    print(f'Void points: {is_void.sum():,}   Non-void: {(~is_void).sum():,}')

    report = {}
    print('\n'+'='*64)
    print('VOID-PIXEL accuracy vs ICESat-2 (the task)')
    print('='*64)
    r_dsf  = stats(fill_s[is_void],  hli[is_void])
    r_cop  = stats(cop_s[is_void],   hli[is_void], coreg=True)   # co-reg removes EGM2008 offset
    r_ff   = stats(ff_s[is_void],    hli[is_void], coreg=True)
    def show(name, r):
        if r: print(f'  {name:<28} MAE={r["mae"]:.2f}m  RMSE={r["rmse"]:.2f}m  bias={r["bias"]:+.2f}m  (n={r["n"]:,})')
        else: print(f'  {name:<28} n/a')
    show('Delta Surface Fill (ours)', r_dsf)
    show('Copernicus bilinear (base)', r_cop)
    show('Feature-Fused (old)', r_ff)
    report['void'] = dict(dsf=r_dsf, copernicus=r_cop, feature_fused=r_ff)

    with open(str(OUT_JSON), 'w') as f: json.dump(report, f, indent=2, default=str)
    print('\n'+'='*64)
    if r_dsf and r_cop:
        d = r_cop['mae'] - r_dsf['mae']
        if d > 0:
            print(f'VERDICT: DSF beats Copernicus by {d:.2f}m on voids '
                  f'({r_dsf["mae"]:.2f} vs {r_cop["mae"]:.2f}).')
        else:
            print(f'VERDICT: DSF does NOT beat Copernicus ({r_dsf["mae"]:.2f} vs {r_cop["mae"]:.2f}). '
                  f'Copernicus paste is already best.')
    print(f'Saved: {OUT_DEM.name} (complete 8m DEM)')
    print(f'Time: {(time.time()-t0):.0f}s')


if __name__ == '__main__':
    main()
