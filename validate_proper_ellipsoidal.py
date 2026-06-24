#!/usr/bin/env python3
"""
PROPER validation in the WGS84 ellipsoidal frame (ICESat-2's native datum).

Key fixes vs all earlier runs:
  - HMA 8m and the SR models are ELLIPSOIDAL -> compared DIRECTLY to ICESat-2 h_li
    with NO geoid correction and NO invented +38m bias correction.
  - Copernicus GLO-30 is EGM2008 orthometric -> its datum offset (the geoid) is
    removed empirically before comparison (that offset is a reference-frame
    difference, not an error, so removing it is legitimate and standard).
  - Reports both raw bias and co-registered (mean-removed) MAE/RMSE -- the
    standard way DEMs are compared to ICESat-2 in the literature.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source <venv>/bin/activate
    python validate_proper_ellipsoidal.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import h5py, pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from pyproj import Transformer

BASE = Path('/Users/haranvs/Downloads/IITJ')
AREA = BASE / 'area'
ICE  = BASE / 'icesat2'
ORIG = AREA / 'Clipped_HMA.tif'
COP  = AREA / 'Copernicus_GLO30.tif'
SR_V1 = Path('/Users/haranvs/Downloads/Claude_IITJ/outputs/SR_v4_Output_AREA_8m.tif')  # v1 raw
SR_V2 = BASE / 'SR_v2bc_AREA_8m.tif'                                                    # v2 raw
OUT_JSON = BASE / 'validation_proper_ellipsoidal.json'


def load_points():
    with rasterio.open(str(ORIG)) as s:
        C = s.crs
        b = transform_bounds(C, 'EPSG:4326', *s.bounds)
    wmin, smin, emax, nmax = b
    recs = []
    for f in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(f), 'r') as h:
            for bm in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if bm not in h: continue
                try:
                    seg = h[f'{bm}/land_ice_segments']
                    lat = seg['latitude'][:]; lon = seg['longitude'][:]
                    el = seg['h_li'][:]; q = seg['atl06_quality_summary'][:]
                    ok = ((lat>=smin)&(lat<=nmax)&(lon>=wmin)&(lon<=emax)&
                          (q==0)&np.isfinite(el)&(el>0)&(el<9000))
                    if ok.sum()>0:
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
                except Exception: pass
    return pd.concat(recs, ignore_index=True)


def samp(path, lons, lats):
    vals = np.full(len(lons), np.nan, dtype='float32')
    with rasterio.open(str(path)) as src:
        tr = Transformer.from_crs('EPSG:4326', src.crs.to_wkt(), always_xy=True)
        xs, ys = tr.transform(lons, lats)
        rr, cc = rasterio.transform.rowcol(src.transform, xs, ys)
        rr = np.asarray(rr); cc = np.asarray(cc)
        ok = (rr>=0)&(rr<src.height)&(cc>=0)&(cc<src.width)
        if ok.any():
            d = src.read(1); nd = src.nodata
            vals[ok] = d[rr[ok], cc[ok]]
            if nd is not None: vals[vals==nd] = np.nan
    return vals


def stats(pred, truth):
    m = np.isfinite(pred) & np.isfinite(truth)
    if m.sum() < 10: return None
    e = pred[m].astype('float64') - truth[m].astype('float64')
    bias = float(np.mean(e))
    ed = e - bias  # co-registered (mean removed)
    return dict(n=int(m.sum()), bias=bias,
                mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e**2))),
                mae_coreg=float(np.mean(np.abs(ed))), rmse_coreg=float(np.sqrt(np.mean(ed**2))),
                p95=float(np.percentile(np.abs(e),95)))


def show(name, r):
    if r is None: print(f'  {name}: n<10'); return
    print(f'  {name} (n={r["n"]:,})')
    print(f'      raw:        bias={r["bias"]:+.2f}m  MAE={r["mae"]:.2f}m  RMSE={r["rmse"]:.2f}m')
    print(f'      co-registered (bias removed):  MAE={r["mae_coreg"]:.2f}m  RMSE={r["rmse_coreg"]:.2f}m')


def main():
    pts = load_points()
    lon = pts['lon'].values; lat = pts['lat'].values; hli = pts['h_li'].values
    print(f'ICESat-2 quality-0 points: {len(pts):,}  (compared in ELLIPSOIDAL frame, no geoid)')

    hma  = samp(ORIG, lon, lat); hma[(hma<-500)|(hma>9000)] = np.nan
    cop  = samp(COP,  lon, lat)
    sr1  = samp(SR_V1, lon, lat) if SR_V1.exists() else np.full(len(pts), np.nan, 'float32')
    sr2  = samp(SR_V2, lon, lat) if SR_V2.exists() else np.full(len(pts), np.nan, 'float32')

    # void mask = where original HMA has no data
    is_void = ~(np.isfinite(hma))
    # NOTE: hma is NaN exactly where original is void (and where out of bounds);
    # restrict to in-area points by requiring at least one DEM sampled
    in_area = np.isfinite(cop) | np.isfinite(sr1) | np.isfinite(sr2) | np.isfinite(hma)
    is_void = is_void & in_area

    # Copernicus datum: remove its EGM2008->ellipsoidal offset (empirical geoid)
    mC = np.isfinite(cop) & np.isfinite(hma)   # estimate offset where HMA(ellip) is valid
    cop_offset = float(np.median(cop[mC] - hli[mC]))
    cop_e = cop - cop_offset
    print(f'Copernicus EGM2008->ellipsoidal offset removed: {cop_offset:+.2f}m (empirical geoid N={-cop_offset:+.2f}m)\n')

    report = {}
    print('='*70)
    print('HMA 8m (original, ellipsoidal) vs ICESat-2  -- ground-truth check')
    print('='*70)
    r = stats(hma, hli); show('HMA all-valid', r); report['hma'] = r

    print('\n'+'='*70)
    print('Copernicus GLO-30 (datum-corrected) vs ICESat-2')
    print('='*70)
    r_all = stats(cop_e, hli); show('Copernicus ALL', r_all)
    r_v   = stats(cop_e[is_void], hli[is_void]); show('Copernicus VOID', r_v)
    report['copernicus'] = dict(all=r_all, void=r_v, offset=cop_offset)

    for tag, sr in [('DS-HAT v1 (epoch150)', sr1), ('DS-HAT v2 (epoch87)', sr2)]:
        if not np.isfinite(sr).any(): continue
        print('\n'+'='*70)
        print(f'{tag} vs ICESat-2  (ellipsoidal, no fake correction)')
        print('='*70)
        ra = stats(sr, hli);             show('ALL', ra)
        rv = stats(sr[is_void], hli[is_void]);   show('VOID', rv)
        rn = stats(sr[~is_void], hli[~is_void]); show('NON-VOID', rn)
        report[tag] = dict(all=ra, void=rv, nonvoid=rn)

    with open(str(OUT_JSON),'w') as f: json.dump(report, f, indent=2, default=str)

    # ── Honest summary table (co-registered = removes seasonal-snow/datum bias) ──
    print('\n'+'='*70)
    print('SUMMARY (co-registered MAE/RMSE = bias removed, the fair metric)')
    print('='*70)
    print(f'{"Method":<26}{"ALL MAE":>10}{"ALL RMSE":>10}{"VOID MAE":>10}{"VOID RMSE":>11}')
    def row(name, d):
        a=d.get('all'); v=d.get('void')
        am = f'{a["mae_coreg"]:.2f}' if a else '-'
        ar = f'{a["rmse_coreg"]:.2f}' if a else '-'
        vm = f'{v["mae_coreg"]:.2f}' if v else '-'
        vr = f'{v["rmse_coreg"]:.2f}' if v else '-'
        print(f'{name:<26}{am:>10}{ar:>10}{vm:>10}{vr:>11}')
    if 'copernicus' in report: row('Copernicus GLO-30', report['copernicus'])
    for tag in ['DS-HAT v1 (epoch150)','DS-HAT v2 (epoch87)']:
        if tag in report: row(tag, report[tag])
    print(f'\nSaved: {OUT_JSON}')


if __name__ == '__main__':
    main()
