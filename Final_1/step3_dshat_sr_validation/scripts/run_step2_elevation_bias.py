"""
run_step2_elevation_bias.py — Bias vs Elevation Band Analysis
==============================================================
For each ICESat-2 point, computes DS-HAT v4 RAW error and groups by elevation.
If bias is roughly constant → global +37.99m correction is justified.
If bias varies by >10m across bands → need spatially-varying correction.

Run:
    cd /Users/haranvs/Downloads/IITJ && source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_step2_elevation_bias.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/step2_elevation_bias.log
"""
import sys, json, warnings, time
from pathlib import Path
warnings.filterwarnings('ignore')

_TORCH = '/Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/lib/python3.14/site-packages'
if _TORCH not in sys.path: sys.path.insert(0, _TORCH)

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import h5py, pandas as pd
from scipy.interpolate import LinearNDInterpolator
from pyproj import Transformer
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

IITJ     = Path('/Users/haranvs/Downloads/IITJ')
AREA     = IITJ / 'area'
ICE      = IITJ / 'icesat2'
OUT      = Path('/Users/haranvs/Downloads/Claude_IITJ')
SR_V4    = OUT / 'outputs' / 'SR_v4_Output_AREA_8m.tif'
SR_V4BC  = OUT / 'outputs' / 'SR_v4bc_Output_AREA_8m.tif'
COP_PATH = AREA / 'Copernicus_GLO30.tif'

BANDS = [
    ('< 3000m',    0,    3000),
    ('3000–3500m', 3000, 3500),
    ('3500–4000m', 3500, 4000),
    ('4000–4500m', 4000, 4500),
    ('4500–5000m', 4500, 5000),
    ('5000–6000m', 5000, 6000),
    ('> 6000m',    6000, 99999),
]


def sample_raster(path, lons, lats):
    vals = np.full(len(lons), np.nan, dtype='float32')
    with rasterio.open(str(path)) as src:
        epsg = src.crs.to_epsg() if src.crs else 4326
        if epsg != 4326:
            t = Transformer.from_crs('EPSG:4326', src.crs.to_wkt(), always_xy=True)
            xs, ys = t.transform(lons, lats)
        else:
            xs, ys = lons, lats
        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        rows = np.asarray(rows); cols = np.asarray(cols)
        v = (rows>=0)&(rows<src.height)&(cols>=0)&(cols<src.width)
        if v.any():
            data = src.read(1); nd = src.nodata
            vals[v] = data[rows[v], cols[v]]
            if nd is not None: vals[vals==nd] = np.nan
    return vals


if __name__ == '__main__':
    print(f'Step 2 started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print('='*65)

    # Load ICESat-2
    with rasterio.open(str(SR_V4)) as src:
        bnds = transform_bounds(src.crs,'EPSG:4326',
                                 src.bounds.left,src.bounds.bottom,
                                 src.bounds.right,src.bounds.top)
    w,s,e,n = bnds
    records = []
    for fpath in sorted(ICE.glob('ATL06*.h5')):
        with h5py.File(str(fpath),'r') as h:
            for beam in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                if beam not in h: continue
                try:
                    lat  = h[f'{beam}/land_ice_segments/latitude'][:]
                    lon  = h[f'{beam}/land_ice_segments/longitude'][:]
                    elev = h[f'{beam}/land_ice_segments/h_li'][:]
                    qual = h[f'{beam}/land_ice_segments/atl06_quality_summary'][:]
                    ok   = ((lat>=s)&(lat<=n)&(lon>=w)&(lon<=e)&
                            (qual==0)&np.isfinite(elev)&(elev>0)&(elev<9000))
                    if ok.sum()>0:
                        records.append(pd.DataFrame(
                            {'lat':lat[ok],'lon':lon[ok],'h_li':elev[ok]}))
                except: pass

    pts = pd.concat(records, ignore_index=True)
    print(f'ICESat-2 points: {len(pts):,}')

    known = np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],
                       [32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N = LinearNDInterpolator(known[:,:2],known[:,2])(
        np.column_stack([pts['lat'].values,pts['lon'].values]))
    pts['h_ref'] = pts['h_li'].values - np.where(np.isfinite(N), N, -41.9)

    print('Sampling SR v4 raw and Copernicus...')
    pts['sr_raw'] = sample_raster(SR_V4,    pts['lon'].values, pts['lat'].values)
    pts['cop']    = sample_raster(COP_PATH, pts['lon'].values, pts['lat'].values)

    pts['sr_err']  = pts['sr_raw'].values  - pts['h_ref'].values
    pts['cop_err'] = pts['cop'].values     - pts['h_ref'].values

    # Band analysis
    print('\n' + '='*78)
    print(f'{"Band":<14} {"N":>6} {"SR Bias":>10} {"SR MAE":>9} '
          f'{"Cop Bias":>10} {"Cop MAE":>9} {"Constant?":>10}')
    print('-'*78)
    band_results = []
    biases = []
    for label, lo, hi in BANDS:
        mask = (pts['h_ref'].values >= lo) & (pts['h_ref'].values < hi)
        ok   = mask & np.isfinite(pts['sr_err'].values)
        if ok.sum() < 10:
            print(f'{label:<14} {"<10 pts":>6}'); continue
        sr_bias = float(np.mean(pts['sr_err'].values[ok]))
        sr_mae  = float(np.mean(np.abs(pts['sr_err'].values[ok])))
        ok_c    = mask & np.isfinite(pts['cop_err'].values)
        c_bias  = float(np.mean(pts['cop_err'].values[ok_c])) if ok_c.sum()>5 else float('nan')
        c_mae   = float(np.mean(np.abs(pts['cop_err'].values[ok_c]))) if ok_c.sum()>5 else float('nan')
        biases.append(sr_bias)
        band_results.append({'band': label, 'lo': lo, 'hi': hi,
                              'n': int(ok.sum()),
                              'sr_bias': sr_bias, 'sr_mae': sr_mae,
                              'cop_bias': c_bias, 'cop_mae': c_mae})
        print(f'{label:<14} {ok.sum():>6,} {sr_bias:>+10.2f} {sr_mae:>9.2f} '
              f'{c_bias:>+10.2f} {c_mae:>9.2f}')

    print('='*78)
    bias_range = max(biases) - min(biases) if len(biases) > 1 else 0
    verdict = ('CONSTANT (global correction justified)'
               if bias_range < 10 else
               f'VARIES by {bias_range:.1f}m (spatially-varying correction recommended)')
    print(f'\nBias range across elevation bands: {bias_range:.2f}m → {verdict}')

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    labels = [r['band'] for r in band_results]
    sr_biases  = [r['sr_bias']  for r in band_results]
    sr_maes    = [r['sr_mae']   for r in band_results]
    cop_biases = [r['cop_bias'] for r in band_results]
    cop_maes   = [r['cop_mae']  for r in band_results]
    x = np.arange(len(labels))

    axes[0].bar(x-0.2, sr_biases,  0.4, label='DS-HAT v4 raw', color='steelblue', alpha=0.8)
    axes[0].bar(x+0.2, cop_biases, 0.4, label='Copernicus',     color='orange',    alpha=0.8)
    axes[0].axhline(0, color='k', lw=1)
    axes[0].axhline(-37.99, color='steelblue', lw=1.5, linestyle='--',
                     label='Global bias (−37.99m)')
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=30, ha='right')
    axes[0].set_ylabel('Bias vs ICESat-2 (m)'); axes[0].legend(fontsize=9)
    axes[0].set_title('Bias by Elevation Band\n(constant → global correction OK)')

    axes[1].bar(x-0.2, sr_maes,  0.4, label='DS-HAT v4 raw', color='steelblue', alpha=0.8)
    axes[1].bar(x+0.2, cop_maes, 0.4, label='Copernicus',     color='orange',    alpha=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, rotation=30, ha='right')
    axes[1].set_ylabel('MAE vs ICESat-2 (m)'); axes[1].legend(fontsize=9)
    axes[1].set_title('MAE by Elevation Band')

    fig.suptitle(f'Step 2: Elevation-Banded Bias Analysis\nBias range={bias_range:.2f}m — {verdict}',
                  fontsize=12, fontweight='bold')
    plt.tight_layout()
    out_plot = OUT/'validation'/'step2_elevation_bias.png'
    plt.savefig(str(out_plot), dpi=150, bbox_inches='tight')
    plt.close()

    out_json = OUT/'validation'/'step2_elevation_bias.json'
    with open(str(out_json),'w') as f:
        json.dump({'bias_range_m': bias_range, 'verdict': verdict,
                   'bands': band_results,
                   'generated': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=2)

    print(f'\nSaved: {out_plot}')
    print(f'Saved: {out_json}')
    print(f'Step 2 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
