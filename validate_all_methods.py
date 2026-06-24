#!/usr/bin/env python3
"""
Validate all void-filled DEMs against ICESat-2 ATL06 (independent ground truth).

Computes for VOID pixels and ALL pixels:
  MAE, RMSE, Bias, n

Groups:
  A) Full tile-503  (12500×12500) — void reference = HMA_DEM8m_MOS_20170716_tile-503.tif
  B) Clipped Manali (4332×4324)  — void reference = area/Clipped_HMA.tif

Usage:
  cd /Users/haranvs/Downloads/IITJ
  source .venv312/bin/activate
  python validate_all_methods.py
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform as rio_transform, transform_bounds
from rasterio.transform import rowcol as rio_rowcol
import h5py, pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = Path('/Users/haranvs/Downloads/IITJ')
CLAUDE = Path('/Users/haranvs/Downloads/Claude_IITJ')
ICE    = BASE / 'icesat2'

# Void references (original HMA with holes)
HMA_FULL    = BASE / 'HMA_DEM8m_MOS_20170716_tile-503.tif'
HMA_CLIPPED = BASE / 'area' / 'Clipped_HMA.tif'

# ── All methods to validate ───────────────────────────────────────────────────
# (label, tif_path, void_ref)
METHODS = [
    # ── Full tile-503 ──────────────────────────────────────────────────────
    ('DSF + Copernicus [full]',
     BASE / 'DSF_FullTile.tif',                             HMA_FULL),

    ('DSF + ALOS [full]',
     BASE / 'tile503_DSF_ALOS.tif',                         HMA_FULL),

    ('GBM terrain + Copernicus [full]',
     BASE / 'tile503_GBM15_COP.tif',                        HMA_FULL),

    ('GBM terrain + ALOS [full]',
     BASE / 'tile503_GBM15_ALOS.tif',                       HMA_FULL),

    ('GBM+SWIR + Copernicus [full]',
     BASE / 'tile503_GBM20_COP.tif',                        HMA_FULL),

    ('GBM+SWIR + ALOS [full]',
     BASE / 'tile503_GBM20_ALOS.tif',                       HMA_FULL),

    ('DSF + FABDEM [full]',
     BASE / 'tile503_DSF_FABDEM.tif',                        HMA_FULL),

    ('GBM terrain + FABDEM [full]',
     BASE / 'tile503_GBM15_FABDEM.tif',                      HMA_FULL),

    ('GBM+SWIR + FABDEM [full]',
     BASE / 'tile503_GBM20_FABDEM.tif',                      HMA_FULL),

    ('GBM old pipeline [full]',
     CLAUDE / 'outputs' / 'GBM_FullTile.tif',               HMA_FULL),

    # ── Clipped Manali area ────────────────────────────────────────────────
    ('DSF + Copernicus [clip]',
     BASE / 'HMA_8m_DeltaSurfaceFill_complete.tif',         HMA_CLIPPED),

    ('GBM 20-feat + Copernicus [clip]',
     CLAUDE / 'outputs' / 'HMA_8m_network_complete.tif',    HMA_CLIPPED),

    ('GBM 20-feat + FABDEM [clip]',
     CLAUDE / 'outputs' / 'HMA_8m_FABDEM_filled.tif',       HMA_CLIPPED),

    ('CRPAG CNN [clip]',
     BASE / 'CRPAG_clipped_filled.tif',                     HMA_CLIPPED),
]

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def load_hma_void(hma_path):
    """Return (hma array, transform, crs, H, W, wgs84 bbox)."""
    with rasterio.open(str(hma_path)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        arr = s.read(1).astype('float32'); nd = s.nodata
    arr[(arr < -500) | (arr > 9000)] = np.nan
    if nd is not None: arr[arr == nd] = np.nan
    bbox = transform_bounds(C, 'EPSG:4326', *rasterio.open(str(hma_path)).bounds)
    return arr, T, C, H, W, bbox


def load_icesat2(bbox):
    wmin, smin, emax, nmax = bbox
    recs = []
    for f in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(f), 'r') as h:
            for bm in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if bm not in h: continue
                try:
                    sg  = h[f'{bm}/land_ice_segments']
                    lat = sg['latitude'][:]
                    lon = sg['longitude'][:]
                    el  = sg['h_li'][:]
                    q   = sg['atl06_quality_summary'][:]
                    ok  = ((lat >= smin) & (lat <= nmax) &
                           (lon >= wmin) & (lon <= emax) &
                           (q == 0) & np.isfinite(el) & (el > 0) & (el < 9000))
                    if ok.sum():
                        recs.append(pd.DataFrame(
                            {'lat': lat[ok], 'lon': lon[ok], 'h_li': el[ok]}))
                except Exception:
                    pass
    return pd.concat(recs, ignore_index=True) if recs else pd.DataFrame()


def pts_to_grid(pts, T, C, H, W):
    """Map ICESat-2 lon/lat → row/col on a raster grid."""
    xs, ys = rio_transform('EPSG:4326', C,
                           pts['lon'].tolist(), pts['lat'].tolist())
    rr, cc = (np.asarray(v) for v in rio_rowcol(T, np.array(xs), np.array(ys)))
    inb    = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    return rr, cc, inb


def stats(pred, truth):
    """Compute MAE / RMSE / Bias / n over finite pairs."""
    m = np.isfinite(pred) & np.isfinite(truth)
    n = int(m.sum())
    if n < 10:
        return None
    e = pred[m].astype('float64') - truth[m].astype('float64')
    return dict(n=n,
                mae=float(np.mean(np.abs(e))),
                rmse=float(np.sqrt(np.mean(e**2))),
                bias=float(np.mean(e)))


def fmt(r):
    if r is None: return '     n/a', '     n/a', '     n/a', '    n/a'
    return (f'{r["mae"]:7.2f}m', f'{r["rmse"]:8.2f}m',
            f'{r["bias"]:+8.2f}m', f'{r["n"]:>8,}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()

    # Pre-load both void references and their ICESat-2 pts
    print('Loading HMA void references and ICESat-2...')
    refs = {}
    for hma_path in [HMA_FULL, HMA_CLIPPED]:
        hma, T, C, H, W, bbox = load_hma_void(hma_path)
        pts = load_icesat2(bbox)
        if len(pts) == 0:
            print(f'  WARNING: 0 ICESat-2 points for {hma_path.name}'); continue
        rr, cc, inb = pts_to_grid(pts, T, C, H, W)
        is_void = np.zeros(len(pts), bool)
        is_void[inb] = ~np.isfinite(hma[rr[inb], cc[inb]])
        hli = pts['h_li'].values
        refs[str(hma_path)] = dict(hma=hma, T=T, C=C, H=H, W=W,
                                   pts=pts, rr=rr, cc=cc, inb=inb,
                                   is_void=is_void, hli=hli)
        print(f'  {hma_path.name}: {len(pts):,} pts  void={is_void.sum():,}  '
              f'non-void={(inb & ~is_void).sum():,}')

    # ── Validate each method ──────────────────────────────────────────────────
    results = {}
    W_COL = 36

    header = (f'\n{"Method":<{W_COL}} {"VOID MAE":>9} {"VOID RMSE":>10}'
              f' {"VOID Bias":>10} {"n void":>9}'
              f' {"ALL MAE":>8} {"ALL RMSE":>9} {"n all":>8}')
    divider = '─' * (W_COL + 70)

    print('\n' + '=' * (W_COL + 70))
    print('VALIDATION vs ICESat-2 ATL06  (quality_summary=0, ellipsoidal h_li)')
    print('Bias = DEM − ICESat-2  (positive = DEM too high)')
    print('=' * (W_COL + 70))

    last_group = None
    for label, tif_path, hma_ref_path in METHODS:
        # Group header
        group = '[full]' if '[full]' in label else '[clip]'
        if group != last_group:
            print(header)
            print(divider)
            last_group = group

        if not tif_path.exists():
            print(f'{label:<{W_COL}}  FILE NOT FOUND: {tif_path.name}')
            results[label] = None
            continue

        ref = refs.get(str(hma_ref_path))
        if ref is None:
            print(f'{label:<{W_COL}}  no ICESat-2 data for this void ref')
            results[label] = None
            continue

        # Load filled DEM
        with rasterio.open(str(tif_path)) as s:
            T2, C2, H2, W2 = s.transform, s.crs, s.height, s.width
            dem = s.read(1).astype('float32'); nd = s.nodata
        dem[(dem < -500) | (dem > 9000)] = np.nan
        if nd is not None: dem[dem == nd] = np.nan

        # Map ICESat-2 pts onto THIS DEM's grid
        pts = ref['pts']
        xs2, ys2 = rio_transform('EPSG:4326', C2,
                                  pts['lon'].tolist(), pts['lat'].tolist())
        rr2, cc2 = (np.asarray(v) for v in rio_rowcol(T2, np.array(xs2), np.array(ys2)))
        inb2 = (rr2 >= 0) & (rr2 < H2) & (cc2 >= 0) & (cc2 < W2)

        pred = np.full(len(pts), np.nan, 'float32')
        pred[inb2] = dem[rr2[inb2], cc2[inb2]]

        hli       = ref['hli']
        is_void   = ref['is_void']
        inb_orig  = ref['inb']

        r_void = stats(pred[is_void],            hli[is_void])
        r_all  = stats(pred[inb_orig & inb2],    hli[inb_orig & inb2])

        v_mae, v_rms, v_bias, v_n = fmt(r_void)
        a_mae, a_rms, _,      a_n = fmt(r_all)

        print(f'{label:<{W_COL}} {v_mae:>9} {v_rms:>10} {v_bias:>10} '
              f'{v_n:>9} {a_mae:>8} {a_rms:>9} {a_n:>8}')

        results[label] = {'VOID': r_void, 'ALL': r_all,
                          'file': str(tif_path)}

    print(divider)

    # ── Best method summary ───────────────────────────────────────────────────
    print('\n── Best method by VOID MAE ─────────────────────────────────────────')
    full_res  = [(l, r) for l, _, hr in METHODS
                 for ll, r in [('', results.get(l))]
                 if '[full]' in l and r and r['VOID']]
    clip_res  = [(l, r) for l, _, hr in METHODS
                 for ll, r in [('', results.get(l))]
                 if '[clip]' in l and r and r['VOID']]

    # Rebuild properly
    full_res = [(l, results[l]) for l, p, hr in METHODS
                if '[full]' in l and results.get(l) and results[l]['VOID']]
    clip_res = [(l, results[l]) for l, p, hr in METHODS
                if '[clip]' in l and results.get(l) and results[l]['VOID']]

    for group_label, group in [('Full tile-503', full_res),
                                ('Clipped Manali', clip_res)]:
        if not group: continue
        ranked = sorted(group, key=lambda x: x[1]['VOID']['mae'])
        print(f'\n  {group_label}:')
        for rank, (lbl, r) in enumerate(ranked, 1):
            v = r['VOID']
            print(f'    #{rank}  {lbl:<{W_COL-4}}  '
                  f'VOID MAE={v["mae"]:.2f}m  RMSE={v["rmse"]:.2f}m  '
                  f'bias={v["bias"]:+.2f}m  n={v["n"]:,}')

    # ── Save JSON ─────────────────────────────────────────────────────────────
    out_json = BASE / 'validation_all_methods.json'
    with open(str(out_json), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'\nFull results saved → {out_json}')
    print(f'Total time: {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
