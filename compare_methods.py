#!/usr/bin/env python3
"""
Compare all void-filling methods on clipped Manali area vs ICESat-2.
Uses rasterio.warp.transform (no pyproj axis-order bug).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform as rio_transform, transform_bounds
from rasterio.transform import rowcol as rio_rowcol
import h5py, pandas as pd

BASE   = Path('/Users/haranvs/Downloads/IITJ')
CLAUDE = Path('/Users/haranvs/Downloads/Claude_IITJ')
ICE    = BASE / 'icesat2'
ORIG   = BASE / 'area' / 'Clipped_HMA.tif'

METHODS = {
    'Copernicus only':   BASE / 'area' / 'Copernicus_GLO30.tif',
    'Delta Surface Fill':BASE / 'HMA_8m_DeltaSurfaceFill_complete.tif',
    'Copernicus + GBM':  CLAUDE / 'outputs' / 'HMA_8m_network_complete.tif',
    'FABDEM + GBM':      CLAUDE / 'outputs' / 'HMA_8m_FABDEM_filled.tif',
    'CRPAG':             BASE / 'CRPAG_clipped_filled.tif',
}

# ── Load HMA original (to identify void pixels) ───────────────────────────────
with rasterio.open(str(ORIG)) as s:
    T_hma, C_hma = s.transform, s.crs
    H, W = s.height, s.width
    hma = s.read(1).astype('float32'); nd = s.nodata
hma[(hma<-500)|(hma>9000)] = np.nan
if nd: hma[hma==nd] = np.nan
bbox = transform_bounds(C_hma, 'EPSG:4326', *rasterio.open(str(ORIG)).bounds)

# ── Load ICESat-2 ─────────────────────────────────────────────────────────────
wmin, smin, emax, nmax = bbox
recs = []
for f in sorted(ICE.glob('ATL06*.h5')):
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
                    recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],'h_li':el[ok]}))
            except Exception: pass
pts = pd.concat(recs, ignore_index=True)
print(f'ICESat-2 points in clipped area: {len(pts):,}')

# Project ICESat-2 onto HMA grid to get void mask
xs_h, ys_h = rio_transform('EPSG:4326', C_hma, pts['lon'].tolist(), pts['lat'].tolist())
rr_h, cc_h = (np.asarray(v) for v in rio_rowcol(T_hma, np.array(xs_h), np.array(ys_h)))
in_hma = (rr_h>=0)&(rr_h<H)&(cc_h>=0)&(cc_h<W)
is_void = np.zeros(len(pts), bool)
is_void[in_hma] = ~np.isfinite(hma[rr_h[in_hma], cc_h[in_hma]])
print(f'Void pts: {is_void.sum():,}   Non-void pts: {(in_hma & ~is_void).sum():,}\n')

# ── Validate each method ──────────────────────────────────────────────────────
results = {}
print(f'{"Method":<22}  {"ALL MAE":>8}  {"VOID MAE":>9}  {"VOID RMSE":>10}  {"VOID Bias":>10}  {"n void":>7}')
print('─'*80)

for name, path in METHODS.items():
    if not path.exists():
        print(f'{name:<22}  file not found: {path.name}')
        continue
    with rasterio.open(str(path)) as s:
        T, C = s.transform, s.crs
        Hd, Wd = s.height, s.width
        dem = s.read(1).astype('float32'); nd2 = s.nodata
    dem[(dem<-500)|(dem>9000)] = np.nan
    if nd2: dem[dem==nd2] = np.nan

    xs, ys = rio_transform('EPSG:4326', C, pts['lon'].tolist(), pts['lat'].tolist())
    rr, cc  = (np.asarray(v) for v in rio_rowcol(T, np.array(xs), np.array(ys)))
    inb = (rr>=0)&(rr<Hd)&(cc>=0)&(cc<Wd)

    pred = np.full(len(pts), np.nan, 'float32')
    pred[inb] = dem[rr[inb], cc[inb]]
    hli = pts['h_li'].values

    def st(mask):
        e = (pred - hli)[mask & np.isfinite(pred)]
        if len(e) < 10: return None
        return dict(n=int(len(e)), mae=float(np.abs(e).mean()),
                    rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()))

    r_all  = st(np.isfinite(hli))
    r_void = st(is_void & np.isfinite(hli))

    results[name] = {'ALL': r_all, 'VOID': r_void}
    all_mae  = f'{r_all["mae"]:.2f}m'  if r_all  else '   n/a'
    void_mae = f'{r_void["mae"]:.2f}m' if r_void else '   n/a'
    void_rms = f'{r_void["rmse"]:.2f}m' if r_void else '   n/a'
    void_b   = f'{r_void["bias"]:+.2f}m' if r_void else '   n/a'
    void_n   = f'{r_void["n"]:,}' if r_void else '  n/a'
    print(f'{name:<22}  {all_mae:>8}  {void_mae:>9}  {void_rms:>10}  {void_b:>10}  {void_n:>7}')

print('─'*80)
json.dump(results, open(str(BASE/'compare_methods_report.json'), 'w'), indent=2)
print(f'\nSaved: compare_methods_report.json')
