"""
validate.py
===========
Validates SR output against HMA ground truth and ICESat-2 ATL06 points.

HOW TO RUN:
    cd /Users/haranvs/Downloads/IITJ
    source venv/bin/activate
    python sr_pipeline/validate.py

INPUTS NEEDED:
    SR_Output_8m.tif                         (from run_inference.py)
    HMA_8m_FeatureFused_BiasCorrected.tif    (ground truth)
    Copernicus_GLO30.tif                     (bilinear baseline)
    Clipped_HMA.tif                          (original HMA for void mask)
    icesat2/ATL06*.h5                        (ICESat-2 files)

OUTPUT:
    validation_report.json
    validation_plots.png
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject as rio_reproject
from rasterio.enums import Resampling
import json, gc

# CONFIG — auto-resolved paths
_HERE  = Path(__file__).parent
_IITJ  = _HERE.parent
_AREA  = _IITJ / 'area'

SR_PATH    = _AREA / 'SR_Output_8m.tif'
TRUTH_PATH = next(
    (p for p in [
        _HERE / 'HMA_8m_FeatureFused_BiasCorrected.tif',
        _AREA / 'fused_fill_outputs' / 'HMA_8m_FeatureFused_BiasCorrected.tif',
        _AREA / 'HMA_8m_FeatureFused_BiasCorrected.tif',
    ] if p.exists()),
    _HERE / 'HMA_8m_FeatureFused_BiasCorrected.tif'
)
COP_PATH   = _AREA / 'Copernicus_GLO30.tif'
ORIG_PATH  = _AREA / 'Clipped_HMA.tif'
ICE_DIR    = _IITJ / 'icesat2'
OUT_JSON   = _AREA / 'validation_report.json'
OUT_PLOT   = _AREA / 'validation_plots.png'


def compute_metrics(pred, truth, name, void_mask=None):
    mask = np.isfinite(pred) & np.isfinite(truth)
    if mask.sum() < 10:
        print(f'  {name}: insufficient points ({mask.sum()})')
        return None
    p, t = pred[mask], truth[mask]
    mae  = float(np.mean(np.abs(p - t)))
    rmse = float(np.sqrt(np.mean((p - t)**2)))
    bias = float(np.mean(p - t))
    ss   = np.sum((t - np.mean(t))**2)
    r2   = float(1 - np.sum((p-t)**2) / ss) if ss > 0 else float('nan')
    p95  = float(np.percentile(np.abs(p - t), 95))
    result = {'n': int(mask.sum()), 'mae': mae, 'rmse': rmse,
              'bias': bias, 'r2': r2, 'p95': p95}
    print(f'\n  {name} (n={mask.sum():,}):')
    print(f'    MAE={mae:.2f}m  RMSE={rmse:.2f}m  Bias={bias:.2f}m  R2={r2:.4f}  P95={p95:.2f}m')
    if void_mask is not None:
        for label, vmask in [('valid_pixels', ~void_mask), ('void_pixels', void_mask)]:
            cm = mask & vmask
            if cm.sum() > 10:
                p2, t2 = pred[cm], truth[cm]
                m2 = float(np.mean(np.abs(p2 - t2)))
                r2v = float(np.sqrt(np.mean((p2-t2)**2)))
                result[label] = {'n': int(cm.sum()), 'mae': m2, 'rmse': r2v}
                print(f'    {label}: n={cm.sum():,}  MAE={m2:.2f}m  RMSE={r2v:.2f}m')
    return result


def load_aligned(src_path, dst_transform, dst_crs, dst_height, dst_width,
                  resampling=Resampling.bilinear):
    out = np.empty((dst_height, dst_width), dtype='float32')
    with rasterio.open(str(src_path)) as src:
        rio_reproject(source=rasterio.band(src, 1), destination=out,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=dst_transform, dst_crs=dst_crs,
                      resampling=resampling,
                      src_nodata=src.nodata, dst_nodata=np.nan)
    return out


def main():
    print('=' * 60)
    print('DS-HAT SR Validation')
    print('=' * 60)

    # File check
    print('\nFile check:')
    for label, p in [('SR output', SR_PATH), ('Ground truth', TRUTH_PATH),
                      ('Copernicus', COP_PATH), ('Original HMA', ORIG_PATH)]:
        ok = p.exists()
        mb = f'{p.stat().st_size/1e6:.1f} MB' if ok else 'MISSING'
        print(f'  {"OK" if ok else "MISS"} {label:<20} {p.name}  {mb}')
        if not ok and label == 'SR output':
            raise FileNotFoundError('Run run_inference.py first.')

    # Load SR output as reference grid
    print('\nLoading SR output...')
    with rasterio.open(str(SR_PATH)) as src:
        dst_transform = src.transform
        dst_crs       = src.crs
        dst_height    = src.height
        dst_width     = src.width
        sr_data       = src.read(1).astype('float32')
        nd = src.nodata
        if nd is not None:
            sr_data[sr_data == nd] = np.nan
    print(f'  {sr_data.shape}  {np.nanmin(sr_data):.1f}-{np.nanmax(sr_data):.1f} m')

    # Load ground truth
    print('Loading ground truth...')
    truth = load_aligned(TRUTH_PATH, dst_transform, dst_crs, dst_height, dst_width)
    gc.collect()

    # Load Copernicus baseline
    print('Loading Copernicus...')
    cop = load_aligned(COP_PATH, dst_transform, dst_crs, dst_height, dst_width)
    gc.collect()

    # Void mask
    print('Building void mask...')
    orig = load_aligned(ORIG_PATH, dst_transform, dst_crs, dst_height, dst_width)
    void_mask = ~(np.isfinite(orig) & (orig > -1000) & (orig < 9000))
    del orig
    gc.collect()
    print(f'  Void={void_mask.mean():.2%}  Valid={(~void_mask).mean():.2%}')

    # Metrics
    print('\n=== Pixel Validation ===')
    sr_m  = compute_metrics(sr_data, truth, 'DS-HAT SR', void_mask)
    cop_m = compute_metrics(cop,     truth, 'Copernicus bilinear', void_mask)

    # ICESat-2
    ice_sr = ice_cop = None
    if ICE_DIR.exists():
        print('\n=== ICESat-2 Validation ===')
        try:
            import h5py, pandas as pd
            from rasterio.warp import transform_bounds
            with rasterio.open(str(SR_PATH)) as src:
                b = src.bounds
            bounds = transform_bounds(dst_crs, 'EPSG:4326',
                                       b.left, b.bottom, b.right, b.top)
            w, s, e, n = bounds
            records = []
            for f in sorted(ICE_DIR.glob('ATL06*.h5')):
                with h5py.File(str(f), 'r') as h:
                    for beam in ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']:
                        if beam not in h:
                            continue
                        try:
                            lat  = h[f'{beam}/land_ice_segments/latitude'][:]
                            lon  = h[f'{beam}/land_ice_segments/longitude'][:]
                            elev = h[f'{beam}/land_ice_segments/h_li'][:]
                            qual = h[f'{beam}/land_ice_segments/atl06_quality_summary'][:]
                            ok   = ((lat>=s)&(lat<=n)&(lon>=w)&(lon<=e)&
                                    (qual==0)&(elev>0)&(elev<9000))
                            if ok.sum() > 0:
                                records.append(pd.DataFrame(
                                    {'lat':lat[ok],'lon':lon[ok],'h_li':elev[ok]}))
                        except Exception:
                            continue
            if records:
                pts = pd.concat(records, ignore_index=True)
                print(f'  Points in area: {len(pts):,}')
                def sample(path, lons, lats):
                    vals = np.full(len(lons), np.nan, dtype='float32')
                    with rasterio.open(str(path)) as src:
                        rows, cols = rasterio.transform.rowcol(
                            src.transform, lons, lats)
                        rows, cols = np.array(rows), np.array(cols)
                        v = ((rows>=0)&(rows<src.height)&
                             (cols>=0)&(cols<src.width))
                        if v.any():
                            d = src.read(1)
                            vals[v] = d[rows[v], cols[v]]
                    return vals
                pts['sr']  = sample(SR_PATH,  pts['lon'].values, pts['lat'].values)
                pts['cop'] = sample(COP_PATH, pts['lon'].values, pts['lat'].values)
                h = pts['h_li'].values
                ice_sr  = compute_metrics(pts['sr'].values,  h, 'DS-HAT vs ICESat-2')
                ice_cop = compute_metrics(pts['cop'].values, h, 'Copernicus vs ICESat-2')
            else:
                print('  No ICESat-2 points in area bounds')
        except Exception as e:
            print(f'  ICESat-2 error: {e}')

    # Summary table
    print('\n' + '=' * 65)
    print(f'{"Method":<32} {"MAE":>7} {"RMSE":>7} {"Bias":>7} {"R2":>7}')
    print('-' * 65)
    for name, m in [('DS-HAT SR (pixel)', sr_m),
                     ('Copernicus bilinear (pixel)', cop_m),
                     ('DS-HAT SR (ICESat-2)', ice_sr),
                     ('Copernicus (ICESat-2)', ice_cop)]:
        if m:
            print(f'{name:<32} {m["mae"]:>7.2f} {m["rmse"]:>7.2f} '
                  f'{m["bias"]:>7.2f} {m["r2"]:>7.4f}')
    print('=' * 65)

    # Plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        mask = np.isfinite(sr_data) & np.isfinite(truth)
        idx  = np.random.choice(np.where(mask.ravel())[0],
                                 min(10000, mask.sum()), replace=False)
        axes[0].scatter(truth.ravel()[idx], sr_data.ravel()[idx],
                         alpha=0.3, s=1, c='steelblue')
        lo = min(truth.ravel()[idx].min(), sr_data.ravel()[idx].min())
        hi = max(truth.ravel()[idx].max(), sr_data.ravel()[idx].max())
        axes[0].plot([lo, hi], [lo, hi], 'r--', lw=1)
        axes[0].set_xlabel('HMA Truth (m)')
        axes[0].set_ylabel('DS-HAT SR (m)')
        if sr_m:
            axes[0].set_title(f'SR vs Truth  MAE={sr_m["mae"]:.1f}m  R2={sr_m["r2"]:.3f}')
        axes[1].hist((sr_data-truth)[mask], bins=100, alpha=0.6,
                      label='DS-HAT SR', color='steelblue', range=(-200,200))
        cop_mask = np.isfinite(cop) & np.isfinite(truth)
        axes[1].hist((cop-truth)[cop_mask], bins=100, alpha=0.6,
                      label='Copernicus', color='orange', range=(-200,200))
        axes[1].axvline(0, color='k', lw=1)
        axes[1].set_xlabel('Error (m)')
        axes[1].set_title('Error Distribution')
        axes[1].legend()
        methods = ['DS-HAT SR', 'Copernicus']
        void_mae, valid_mae = [], []
        for m in [sr_m, cop_m]:
            void_mae.append(m['void_pixels']['mae'] if m and 'void_pixels' in m else 0)
            valid_mae.append(m['valid_pixels']['mae'] if m and 'valid_pixels' in m else 0)
        x = np.arange(2)
        axes[2].bar(x-0.2, valid_mae, 0.4, label='Valid', color='steelblue')
        axes[2].bar(x+0.2, void_mae,  0.4, label='Void',  color='coral')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(methods)
        axes[2].set_ylabel('MAE (m)')
        axes[2].set_title('MAE by pixel type')
        axes[2].legend()
        plt.tight_layout()
        plt.savefig(str(OUT_PLOT), dpi=150, bbox_inches='tight')
        print(f'\nPlot saved: {OUT_PLOT}')
    except Exception as e:
        print(f'Plot failed: {e}')

    # Save JSON
    report = {'pixel': {'ds_hat_sr': sr_m, 'copernicus': cop_m},
              'icesat2': {'ds_hat_sr': ice_sr, 'copernicus': ice_cop}}
    with open(str(OUT_JSON), 'w') as f:
        json.dump(report, f, indent=2)
    print(f'Report: {OUT_JSON}')


if __name__ == '__main__':
    main()
