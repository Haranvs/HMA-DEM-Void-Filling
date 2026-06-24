#!/usr/bin/env python3
"""
FINAL 8m DEM = real HMA (where valid) + datum-shifted Copernicus (in voids).

This is the honest deliverable. We proved (3 ways) that nothing beats simple
datum-corrected Copernicus in the voids (~12m vs ICESat-2):
  - SR not viable (Sentinel-2 high-freq R2 = 0.05)
  - DS-HAT loses to bilinear once datums are correct
  - DSF / feature-fused poison large voids in steep terrain

So in voids we use Copernicus shifted into HMA's ellipsoidal frame by a single
global offset (median of HMA - Copernicus over valid pixels). No interpolation,
nothing to break.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source /Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/bin/activate
    python build_final_dem.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
import rasterio
from rasterio.warp import reproject as rio_reproject, transform_bounds
from rasterio.enums import Resampling
import h5py, pandas as pd
from pyproj import Transformer

BASE = Path('/Users/haranvs/Downloads/IITJ'); AREA = BASE / 'area'; ICE = BASE / 'icesat2'
ORIG = AREA / 'Clipped_HMA.tif'
COP  = AREA / 'Copernicus_GLO30.tif'
OUT_DEM  = BASE / 'HMA_8m_FINAL_complete.tif'
OUT_SRC  = BASE / 'HMA_8m_FINAL_source.tif'     # 1=real HMA, 2=Copernicus-filled
OUT_JSON = BASE / 'final_dem_report.json'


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


def sample(arr, lons, lats, T, C):
    vals = np.full(len(lons), np.nan, 'float32')
    tr = Transformer.from_crs('EPSG:4326', C.to_wkt(), always_xy=True)
    xs, ys = tr.transform(lons, lats)
    rr, cc = rasterio.transform.rowcol(T, xs, ys); rr = np.asarray(rr); cc = np.asarray(cc)
    ok = (rr >= 0) & (rr < arr.shape[0]) & (cc >= 0) & (cc < arr.shape[1])
    if ok.any(): vals[ok] = arr[rr[ok], cc[ok]]
    return vals


def stats(pred, truth, coreg=False):
    m = np.isfinite(pred) & np.isfinite(truth)
    if m.sum() < 10: return None
    e = pred[m].astype('float64') - truth[m].astype('float64'); bias = float(np.mean(e))
    if coreg: e = e - bias
    return dict(n=int(m.sum()), bias=bias, mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))), p95=float(np.percentile(np.abs(e), 95)))


def main():
    with rasterio.open(str(ORIG)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        profile = s.profile.copy()
        hma = s.read(1).astype('float32'); nd = s.nodata
    hma[(hma < -500) | (hma > 9000)] = np.nan
    if nd is not None: hma[hma == nd] = np.nan
    valid = np.isfinite(hma); void = ~valid
    print(f'Grid {H}x{W}  void {void.mean():.0%}')

    # IMPORTANT: do NOT nearest-fill Copernicus -- its clip is smaller than the
    # HMA extent, and extrapolating its edge values produces garbage. Keep NaN
    # where Copernicus genuinely has no data.
    cop = load_aligned(COP, T, C, H, W, Resampling.bilinear)   # NaN outside coverage
    cop_cov = np.isfinite(cop)

    # Global datum shift, estimated only where BOTH HMA and Copernicus are valid
    both = valid & cop_cov
    offset = float(np.nanmedian(hma[both] - cop[both]))
    cop_shifted = cop + offset
    print(f'Copernicus datum shift (median HMA-Cop): {offset:+.2f}m  '
          f'(estimated on {both.sum():,} px)')

    fillmask = void & cop_cov                     # voids we can actually fill
    final = hma.copy()
    final[fillmask] = cop_shifted[fillmask]       # uncovered voids stay NaN
    source = np.where(valid, 1, np.where(fillmask, 2, 0)).astype('uint8')
    covered = np.isfinite(final).mean()
    print(f'Coverage: real HMA {valid.mean():.0%}, Cop-filled {fillmask.mean():.0%}, '
          f'uncovered {1-covered:.0%}')

    prof = profile.copy()
    prof.update(dtype='float32', count=1, nodata=np.nan, compress='deflate', predictor=3)
    for k in ['_FillValue', 'missing_value']: prof.pop(k, None)
    with rasterio.open(str(OUT_DEM), 'w', **prof) as d: d.write(final, 1)
    sp = profile.copy(); sp.update(dtype='uint8', count=1, nodata=0, compress='deflate')
    for k in ['_FillValue', 'missing_value', 'predictor']: sp.pop(k, None)
    with rasterio.open(str(OUT_SRC), 'w', **sp) as d: d.write(source, 1)
    print(f'Saved: {OUT_DEM.name}, {OUT_SRC.name}')

    # ── ICESat-2 validation (ellipsoidal, no geoid) ────────────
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
                    if ok.sum()>0: recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
                except Exception: pass
    pts = pd.concat(recs, ignore_index=True)
    lon = pts['lon'].values; lat = pts['lat'].values; hli = pts['h_li'].values

    hs = sample(hma, lon, lat, T, C); is_void = ~np.isfinite(hs)
    fs = sample(final, lon, lat, T, C)
    print(f'\nICESat-2 points: {len(pts):,}  void={is_void.sum():,}  non-void={(~is_void).sum():,}')

    r_all  = stats(fs, hli, coreg=True)
    r_void = stats(fs[is_void], hli[is_void], coreg=True)
    r_nv   = stats(fs[~is_void], hli[~is_void], coreg=True)
    print('\n=== FINAL 8m DEM vs ICESat-2 (co-registered) ===')
    for nm, r in [('ALL', r_all), ('VOID (Cop-filled)', r_void), ('NON-VOID (real HMA)', r_nv)]:
        if r: print(f'  {nm:<22} MAE={r["mae"]:.2f}m  RMSE={r["rmse"]:.2f}m  (n={r["n"]:,})')

    json.dump(dict(offset=offset, all=r_all, void=r_void, nonvoid=r_nv),
              open(str(OUT_JSON), 'w'), indent=2, default=str)
    print(f'\nDeliverable: {OUT_DEM.name}  (real HMA + datum-shifted Copernicus voids)')


if __name__ == '__main__':
    main()
