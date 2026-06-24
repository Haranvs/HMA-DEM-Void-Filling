"""
run_step1_void_split.py — ICESat-2 Validation Split by Void vs Non-Void
=========================================================================
Re-samples SR_v4bc and Copernicus at all 32,363 ICESat-2 quality-0 points,
splits them by whether each point falls inside an original HMA void,
and reports MAE/RMSE/Bias/R² separately for each group.

Run:
    cd /Users/haranvs/Downloads/IITJ && source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_step1_void_split.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/step1_void_split.log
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

IITJ   = Path('/Users/haranvs/Downloads/IITJ')
AREA   = IITJ / 'area'
SR_DIR = IITJ / 'sr_pipeline'
ICE    = IITJ / 'icesat2'
OUT    = Path('/Users/haranvs/Downloads/Claude_IITJ')

SR_V4BC  = OUT / 'outputs' / 'SR_v4bc_Output_AREA_8m.tif'
SR_V4    = OUT / 'outputs' / 'SR_v4_Output_AREA_8m.tif'
COP_PATH = AREA / 'Copernicus_GLO30.tif'
ORIG_PATH= AREA / 'Clipped_HMA.tif'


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


def metrics_group(pred, truth, label):
    mask = np.isfinite(pred) & np.isfinite(truth)
    if mask.sum() < 5:
        print(f'    {label}: n={mask.sum()} — skip'); return None
    p, t = pred[mask].astype('float64'), truth[mask].astype('float64')
    err  = p - t
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    ss   = float(np.sum((t-t.mean())**2))
    r2   = float(1 - np.sum(err**2)/ss) if ss > 0 else float('nan')
    p95  = float(np.percentile(np.abs(err), 95))
    print(f'    {label} (n={mask.sum():,}): '
          f'MAE={mae:.2f}m  RMSE={rmse:.2f}m  Bias={bias:.2f}m  '
          f'R2={r2:.4f}  P95={p95:.2f}m')
    return {'n': int(mask.sum()), 'mae': mae, 'rmse': rmse,
            'bias': bias, 'r2': r2, 'p95': p95}


if __name__ == '__main__':
    print(f'Step 1 started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print('='*65)

    # Load ICESat-2 points
    with rasterio.open(str(SR_V4BC)) as src:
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
    print(f'Total ICESat-2 quality-0 points: {len(pts):,}')

    # Geoid correction
    known = np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],
                       [32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N = LinearNDInterpolator(known[:,:2],known[:,2])(
        np.column_stack([pts['lat'].values,pts['lon'].values]))
    N = np.where(np.isfinite(N), N, -41.9)
    pts['h_ref'] = pts['h_li'].values - N

    # Sample all rasters
    print('Sampling rasters...')
    pts['sr_bc']    = sample_raster(SR_V4BC,   pts['lon'].values, pts['lat'].values)
    pts['sr_raw']   = sample_raster(SR_V4,     pts['lon'].values, pts['lat'].values)
    pts['cop']      = sample_raster(COP_PATH,  pts['lon'].values, pts['lat'].values)
    pts['orig_hma'] = sample_raster(ORIG_PATH, pts['lon'].values, pts['lat'].values)

    # Void flag: point is in a void if original HMA is missing there
    pts['is_void'] = ~(np.isfinite(pts['orig_hma'].values) &
                       (pts['orig_hma'].values > -1000) &
                       (pts['orig_hma'].values < 9000))

    n_void    = pts['is_void'].sum()
    n_nonvoid = (~pts['is_void']).sum()
    print(f'\nPoint breakdown: non-void={n_nonvoid:,}  void={n_void:,}  '
          f'({n_void/len(pts)*100:.1f}% in voids)')

    h = pts['h_ref'].values
    results = {}

    print('\n=== DS-HAT v4bc vs ICESat-2 ===')
    results['dshat_all']     = metrics_group(pts['sr_bc'].values, h, 'ALL points')
    results['dshat_nonvoid'] = metrics_group(
        pts['sr_bc'].values[~pts['is_void']], h[~pts['is_void']], 'NON-VOID points')
    results['dshat_void']    = metrics_group(
        pts['sr_bc'].values[pts['is_void']],  h[pts['is_void']],  'VOID points')

    print('\n=== Copernicus bilinear vs ICESat-2 ===')
    results['cop_all']     = metrics_group(pts['cop'].values, h, 'ALL points')
    results['cop_nonvoid'] = metrics_group(
        pts['cop'].values[~pts['is_void']], h[~pts['is_void']], 'NON-VOID points')
    results['cop_void']    = metrics_group(
        pts['cop'].values[pts['is_void']],  h[pts['is_void']],  'VOID points')

    # Summary table
    print('\n' + '='*72)
    print(f'{"Region":<20} {"DS-HAT v4bc MAE":>18} {"Copernicus MAE":>16} {"Winner":>10}')
    print('-'*72)
    for region, dk, ck in [
        ('ALL points',      'dshat_all',     'cop_all'),
        ('NON-VOID pixels', 'dshat_nonvoid', 'cop_nonvoid'),
        ('VOID pixels',     'dshat_void',    'cop_void'),
    ]:
        dm = results[dk]['mae'] if results[dk] else float('nan')
        cm = results[ck]['mae'] if results[ck] else float('nan')
        winner = '✓ DS-HAT' if dm < cm else 'Copernicus'
        print(f'{region:<20} {dm:>15.2f}m  {cm:>13.2f}m  {winner:>10}')
    print('='*72)

    # Save
    out_json = OUT/'validation'/'step1_void_split.json'
    out_csv  = OUT/'validation'/'step1_void_split.csv'
    with open(str(out_json),'w') as f:
        json.dump({'results': results, 'n_void': int(n_void),
                   'n_nonvoid': int(n_nonvoid),
                   'generated': time.strftime('%Y-%m-%d %H:%M:%S')},
                  f, indent=2)

    rows = []
    for region, dk, ck in [('ALL','dshat_all','cop_all'),
                             ('NON_VOID','dshat_nonvoid','cop_nonvoid'),
                             ('VOID','dshat_void','cop_void')]:
        d = results[dk] or {}; c = results[ck] or {}
        rows.append({'region': region,
                     'dshat_mae':  round(d.get('mae',float('nan')),3),
                     'dshat_rmse': round(d.get('rmse',float('nan')),3),
                     'dshat_bias': round(d.get('bias',float('nan')),3),
                     'dshat_r2':   round(d.get('r2',float('nan')),4),
                     'cop_mae':    round(c.get('mae',float('nan')),3),
                     'cop_rmse':   round(c.get('rmse',float('nan')),3)})
    pd.DataFrame(rows).to_csv(str(out_csv), index=False)
    print(f'\nSaved: {out_json}\nSaved: {out_csv}')
    print(f'Step 1 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
