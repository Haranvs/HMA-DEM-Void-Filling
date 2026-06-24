"""
validate_with_icesat2.py
========================
Extracts ICESat-2 ATL06 land-ice elevation points over your study area,
samples the filled DEM at those locations, and computes honest validation
metrics (MAE, RMSE, R², Bias, P95).

INPUTS
------
  /Users/haranvs/Downloads/IITJ/icesat2/          ← folder of ATL06 .h5 files
  /Users/haranvs/Downloads/IITJ/area/HMA_8m_FeatureFused_Filled.tif  ← filled DEM
  /Users/haranvs/Downloads/IITJ/area/Clipped_HMA.tif                 ← original DEM

OUTPUT
------
  /Users/haranvs/Downloads/IITJ/area/icesat2_validation_report.json
  /Users/haranvs/Downloads/IITJ/area/icesat2_validation_plot.png

HOW TO RUN
----------
  cd /Users/haranvs/Downloads/IITJ
  source venv/bin/activate
  pip install h5py rasterio numpy scipy scikit-learn matplotlib pyproj pandas
  python validate_with_icesat2.py
"""

from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import h5py
import rasterio
from rasterio.sample import sample_gen
from pyproj import Transformer
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE         = Path('/Users/haranvs/Downloads/IITJ')
ICESAT2_DIR  = BASE / 'icesat2'
FILLED_DEM   = BASE / 'area' / 'HMA_8m_FeatureFused_Filled.tif'
ORIGINAL_DEM = BASE / 'area' / 'Clipped_HMA.tif'
OUT_DIR      = BASE / 'area'

# ATL06 beam names (3 strong + 3 weak beams)
BEAMS = ['gt1l', 'gt1r', 'gt2l', 'gt2r', 'gt3l', 'gt3r']

# Quality filters
MAX_SIGMA_H    = 1.0    # max along-track elevation uncertainty (m)
MIN_N_FIT_PTS  = 10     # min number of photons used in segment fit
MAX_ATM_CORR   = 3.0    # max atmosphere correction magnitude (m)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Extract ATL06 points from all .h5 files
# ─────────────────────────────────────────────────────────────────────────────
def extract_atl06_points(h5_path: Path) -> pd.DataFrame:
    """
    Extract land-ice elevation segments from one ATL06 HDF5 file.
    Returns a DataFrame with columns: lon, lat, h_li, h_li_sigma, beam.
    """
    rows = []
    try:
        with h5py.File(str(h5_path), 'r') as f:
            for beam in BEAMS:
                if beam not in f:
                    continue
                grp = f[beam]
                if 'land_ice_segments' not in grp:
                    continue
                lis = grp['land_ice_segments']

                # Core variables
                try:
                    lat        = lis['latitude'][:]
                    lon        = lis['longitude'][:]
                    h_li       = lis['h_li'][:]           # WGS84 ellipsoid height (m)
                    h_li_sigma = lis['h_li_sigma'][:]     # uncertainty
                except KeyError:
                    continue

                # Optional quality fields — graceful fallback
                try:
                    n_fit = lis['fit_statistics']['n_fit_photons'][:]
                except KeyError:
                    n_fit = np.full(len(lat), 20)

                try:
                    atm = np.abs(lis['geophysical']['r_eff'][:])
                except KeyError:
                    atm = np.zeros(len(lat))

                # Quality mask
                valid = (
                    np.isfinite(h_li)
                    & np.isfinite(h_li_sigma)
                    & (h_li_sigma < MAX_SIGMA_H)
                    & (h_li > -500) & (h_li < 9000)   # plausible elevation
                    & (n_fit >= MIN_N_FIT_PTS)
                )

                for i in np.where(valid)[0]:
                    rows.append({
                        'lon'      : float(lon[i]),
                        'lat'      : float(lat[i]),
                        'h_li'     : float(h_li[i]),
                        'sigma'    : float(h_li_sigma[i]),
                        'beam'     : beam,
                        'file'     : h5_path.name,
                    })
    except Exception as e:
        print(f"  WARNING: Could not read {h5_path.name}: {e}")

    return pd.DataFrame(rows)


def load_all_atl06(icesat2_dir: Path,
                   bbox: dict) -> pd.DataFrame:
    """
    Load all ATL06 .h5 files, filter to bounding box.
    bbox = {'west': , 'east': , 'south': , 'north': }
    """
    h5_files = list(icesat2_dir.glob('*.h5')) + \
               list(icesat2_dir.glob('ATL06*.h5'))

    # Deduplicate
    h5_files = list({p.name: p for p in h5_files}.values())

    if not h5_files:
        raise FileNotFoundError(
            f"No .h5 files found in {icesat2_dir}\n"
            f"Download ATL06 files from https://search.earthdata.nasa.gov\n"
            f"Search: ATL06  |  Spatial filter: your study area\n"
            f"Date range: 2019-01-01 to 2024-12-31"
        )

    print(f"  Found {len(h5_files)} ATL06 file(s)")
    all_dfs = []
    for f in sorted(h5_files):
        df = extract_atl06_points(f)
        if len(df):
            # Clip to bounding box
            df = df[
                (df['lon'] >= bbox['west'])  & (df['lon'] <= bbox['east']) &
                (df['lat'] >= bbox['south']) & (df['lat'] <= bbox['north'])
            ]
            if len(df):
                all_dfs.append(df)
                print(f"    {f.name}: {len(df)} valid points")

    if not all_dfs:
        raise ValueError(
            "No ATL06 points found inside your study area bounding box.\n"
            "Check that your .h5 files cover the region:\n"
            f"  {bbox}"
        )

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total ATL06 points in study area: {len(combined):,}")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Get DEM bounding box in WGS84
# ─────────────────────────────────────────────────────────────────────────────
def dem_bbox_wgs84(dem_path: Path) -> dict:
    with rasterio.open(str(dem_path)) as src:
        bounds = src.bounds
        crs    = src.crs
    t = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    west, south = t.transform(bounds.left,  bounds.bottom)
    east, north = t.transform(bounds.right, bounds.top)
    # Add small buffer
    buf = 0.01
    return {
        'west' : west  - buf,
        'east' : east  + buf,
        'south': south - buf,
        'north': north + buf,
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Sample DEM at ICESat-2 point locations
# ─────────────────────────────────────────────────────────────────────────────
def sample_dem_at_points(dem_path: Path,
                         lons: np.ndarray,
                         lats: np.ndarray) -> np.ndarray:
    """
    Sample raster values at (lon, lat) WGS84 coordinates.
    Handles CRS reprojection automatically.
    Returns array of sampled elevations (NaN where outside raster).
    """
    with rasterio.open(str(dem_path)) as src:
        dem_crs = src.crs
        t = Transformer.from_crs('EPSG:4326', dem_crs, always_xy=True)
        xs, ys = t.transform(lons, lats)
        coords  = list(zip(xs, ys))
        sampled = np.array([v[0] for v in src.sample(coords, masked=True)],
                           dtype='float32')
        nodata  = src.nodata
        if nodata is not None:
            sampled = np.where(sampled == nodata, np.nan, sampled)
    return sampled


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Compute metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(pred: np.ndarray,
                    ref: np.ndarray,
                    label: str) -> dict:
    diff = pred - ref
    m = {
        'label'           : label,
        'n_points'        : int(len(diff)),
        'MAE_m'           : float(np.mean(np.abs(diff))),
        'RMSE_m'          : float(np.sqrt(np.mean(diff**2))),
        'Bias_m'          : float(np.mean(diff)),
        'Std_m'           : float(np.std(diff)),
        'P95_abs_error_m' : float(np.percentile(np.abs(diff), 95)),
        'R2'              : float(r2_score(ref, pred)),
        'Pearson_r'       : float(stats.pearsonr(ref, pred)[0]),
    }
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    print(f"  Points scored  : {m['n_points']:,}")
    print(f"  MAE            : {m['MAE_m']:.3f} m")
    print(f"  RMSE           : {m['RMSE_m']:.3f} m")
    print(f"  Bias           : {m['Bias_m']:.3f} m  "
          f"({'DEM high' if m['Bias_m']>0 else 'DEM low'})")
    print(f"  Std of errors  : {m['Std_m']:.3f} m")
    print(f"  P95 abs error  : {m['P95_abs_error_m']:.3f} m")
    print(f"  R²             : {m['R2']:.4f}")
    print(f"  Pearson r      : {m['Pearson_r']:.4f}")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Classify points as void vs non-void in original HMA
# ─────────────────────────────────────────────────────────────────────────────
def classify_void_points(original_dem_path: Path,
                         lons: np.ndarray,
                         lats: np.ndarray) -> np.ndarray:
    """Returns boolean array: True = point falls in a void of original HMA."""
    original_vals = sample_dem_at_points(original_dem_path, lons, lats)
    return ~np.isfinite(original_vals)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Plots
# ─────────────────────────────────────────────────────────────────────────────
def make_plots(df_valid: pd.DataFrame,
               filled_elev: np.ndarray,
               original_elev: np.ndarray,
               is_void: np.ndarray,
               out_path: Path) -> None:

    ref    = df_valid['h_li'].values
    diff_f = filled_elev   - ref
    diff_o = original_elev - ref

    fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=120)
    fig.suptitle(
        'ICESat-2 ATL06 Validation\n'
        'Filled DEM vs Original HMA vs ICESat-2 Reference',
        fontsize=14, fontweight='bold'
    )

    # ── Panel 1: Scatter filled DEM vs ICESat-2 ──────────────────────────
    ax = axes[0, 0]
    sc = ax.scatter(ref, filled_elev, c=df_valid['sigma'],
                    cmap='viridis_r', s=8, alpha=0.6, vmin=0, vmax=0.5)
    plt.colorbar(sc, ax=ax, label='ICESat-2 σ (m)')
    mn, mx = ref.min(), ref.max()
    ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='1:1 line')
    ax.set_xlabel('ICESat-2 h_li (m)')
    ax.set_ylabel('Filled DEM (m)')
    ax.set_title(f'Filled DEM vs ICESat-2\nR²={r2_score(ref, filled_elev):.4f}')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Panel 2: Error histogram ──────────────────────────────────────────
    ax = axes[0, 1]
    ax.hist(diff_f, bins=60, color='steelblue', alpha=0.7,
            label='Filled DEM', edgecolor='white', linewidth=0.3)
    if np.isfinite(diff_o).any():
        valid_o = np.isfinite(diff_o)
        ax.hist(diff_o[valid_o], bins=60, color='orange', alpha=0.6,
                label='Original HMA', edgecolor='white', linewidth=0.3)
    ax.axvline(0, color='red', lw=1.5, linestyle='--')
    ax.axvline(np.mean(diff_f), color='blue', lw=1.5,
               linestyle=':', label=f'Bias={np.mean(diff_f):.2f}m')
    ax.set_xlabel('DEM − ICESat-2 (m)')
    ax.set_ylabel('Count')
    ax.set_title('Error Distribution')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Panel 3: Void vs non-void error comparison ────────────────────────
    ax = axes[0, 2]
    labels, data_sets, colors = [], [], []
    if is_void.sum() > 5:
        labels.append(f'Void pixels\n(n={is_void.sum()})')
        data_sets.append(diff_f[is_void])
        colors.append('#e74c3c')
    non_void = ~is_void
    if non_void.sum() > 5:
        labels.append(f'Non-void pixels\n(n={non_void.sum()})')
        data_sets.append(diff_f[non_void])
        colors.append('#2ecc71')
    if data_sets:
        bp = ax.boxplot(data_sets, labels=labels, patch_artist=True,
                        medianprops={'color': 'black', 'lw': 2})
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
    ax.axhline(0, color='red', lw=1.5, linestyle='--')
    ax.set_ylabel('Filled DEM − ICESat-2 (m)')
    ax.set_title('Error: Void vs Non-Void Pixels\n(Key validation)')
    ax.grid(alpha=0.3)

    # ── Panel 4: Spatial map of errors ───────────────────────────────────
    ax = axes[1, 0]
    v = np.percentile(np.abs(diff_f), 95)
    sc2 = ax.scatter(df_valid['lon'], df_valid['lat'],
                     c=diff_f, cmap='coolwarm',
                     vmin=-v, vmax=v, s=12, alpha=0.8)
    plt.colorbar(sc2, ax=ax, label='Error (m)')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title('Spatial Distribution of Errors')
    ax.grid(alpha=0.3)

    # ── Panel 5: Error vs elevation ───────────────────────────────────────
    ax = axes[1, 1]
    ax.scatter(ref, diff_f, s=6, alpha=0.4, color='steelblue')
    # Running median
    bins   = np.percentile(ref, np.linspace(0, 100, 20))
    bin_idx = np.digitize(ref, bins)
    bin_med = [np.median(diff_f[bin_idx == i])
               for i in range(1, len(bins))
               if (bin_idx == i).sum() > 3]
    bin_ctr = [(bins[i] + bins[i+1]) / 2
               for i in range(len(bins)-1)
               if (bin_idx == (i+1)).sum() > 3]
    if bin_ctr:
        ax.plot(bin_ctr, bin_med, 'r-o', lw=2, ms=5, label='Running median')
    ax.axhline(0, color='black', lw=1, linestyle='--')
    ax.set_xlabel('ICESat-2 elevation (m)')
    ax.set_ylabel('Error (m)')
    ax.set_title('Error vs Elevation\n(detects elevation-dependent bias)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Panel 6: Cumulative error ─────────────────────────────────────────
    ax = axes[1, 2]
    abs_err_sorted = np.sort(np.abs(diff_f))
    cdf = np.arange(1, len(abs_err_sorted)+1) / len(abs_err_sorted)
    ax.plot(abs_err_sorted, cdf * 100, 'b-', lw=2, label='Filled DEM')
    if np.isfinite(diff_o).any():
        valid_o = np.isfinite(diff_o)
        abs_o   = np.sort(np.abs(diff_o[valid_o]))
        cdf_o   = np.arange(1, len(abs_o)+1) / len(abs_o)
        ax.plot(abs_o, cdf_o * 100, 'orange', lw=2,
                linestyle='--', label='Original HMA (non-void)')
    ax.axvline(10, color='gray', lw=1, linestyle=':',  label='10m threshold')
    ax.axvline(30, color='red',  lw=1, linestyle='--', label='30m threshold')
    ax.set_xlabel('Absolute error (m)')
    ax.set_ylabel('Cumulative % of points')
    ax.set_title('Cumulative Error Distribution')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, min(200, abs_err_sorted.max()))

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nSaved validation plot → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  ICESat-2 ATL06 DEM Validation")
    print("=" * 60 + "\n")

    # ── Check inputs ──────────────────────────────────────────────────────
    for p in [FILLED_DEM, ORIGINAL_DEM, ICESAT2_DIR]:
        if not p.exists():
            raise FileNotFoundError(f"Not found: {p}")
        print(f"  ✓  {p}")

    # ── Get DEM bounding box ──────────────────────────────────────────────
    print("\nReading DEM bounding box …")
    bbox = dem_bbox_wgs84(FILLED_DEM)
    print(f"  Study area: N={bbox['north']:.4f} S={bbox['south']:.4f} "
          f"W={bbox['west']:.4f} E={bbox['east']:.4f}")

    # ── Load ICESat-2 points ──────────────────────────────────────────────
    print("\nLoading ICESat-2 ATL06 points …")
    df = load_all_atl06(ICESAT2_DIR, bbox)

    # ── Sample DEMs at ICESat-2 locations ─────────────────────────────────
    print("\nSampling filled DEM at ICESat-2 locations …")
    lons = df['lon'].values
    lats = df['lat'].values

    filled_elev   = sample_dem_at_points(FILLED_DEM,   lons, lats)
    original_elev = sample_dem_at_points(ORIGINAL_DEM, lons, lats)

    # ── Keep only points where filled DEM has valid values ────────────────
    valid = np.isfinite(filled_elev)
    df           = df[valid].reset_index(drop=True)
    filled_elev  = filled_elev[valid]
    original_elev = original_elev[valid]
    lons, lats   = lons[valid], lats[valid]

    print(f"  Points with valid filled DEM sample: {len(df):,}")

    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} valid sample points — not enough for meaningful validation.\n"
            "Download more ATL06 files covering your area and date range."
        )

    # ── Classify void vs non-void ─────────────────────────────────────────
    is_void = classify_void_points(ORIGINAL_DEM, lons, lats)
    print(f"\n  Points in void regions    : {is_void.sum():,}  "
          f"← most important for validation")
    print(f"  Points in non-void regions: {(~is_void).sum():,}")

    # ── Compute metrics ───────────────────────────────────────────────────
    ref = df['h_li'].values

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    m_all   = compute_metrics(filled_elev, ref,
                               'Filled DEM vs ICESat-2 (ALL points)')

    results = {'all_points': m_all}

    if is_void.sum() >= 10:
        m_void  = compute_metrics(filled_elev[is_void], ref[is_void],
                                   'Filled DEM vs ICESat-2 (VOID pixels only) ← KEY')
        results['void_pixels'] = m_void
    else:
        print(f"\n  Not enough void-pixel samples ({is_void.sum()}) "
              f"for separate void metric — need ≥10.")

    if (~is_void).sum() >= 10:
        m_nonvoid = compute_metrics(filled_elev[~is_void], ref[~is_void],
                                     'Filled DEM vs ICESat-2 (non-void pixels)')
        results['nonvoid_pixels'] = m_nonvoid

    # ── Interpretation ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    key_metric = results.get('void_pixels', m_all)
    mae  = key_metric['MAE_m']
    r2   = key_metric['R2']
    bias = key_metric['Bias_m']

    if   mae < 5  and r2 > 0.98:
        grade = "EXCELLENT — publication quality"
    elif mae < 15 and r2 > 0.95:
        grade = "VERY GOOD — suitable for glaciological / hydrological analysis"
    elif mae < 30 and r2 > 0.90:
        grade = "GOOD — suitable for regional terrain analysis"
    elif mae < 60 and r2 > 0.75:
        grade = "FAIR — usable with caution; large voids may be unreliable"
    else:
        grade = "POOR — review input data and void extent"

    print(f"  Grade  : {grade}")
    print(f"  MAE    : {mae:.2f} m")
    print(f"  R²     : {r2:.4f}")
    print(f"  Bias   : {bias:.2f} m  "
          f"({'filled DEM is systematically high' if bias > 0 else 'filled DEM is systematically low'})")
    print(f"\n  NOTE: Metrics on VOID pixels are the honest measure.")
    print(f"        Non-void metrics just confirm original HMA quality.")

    # ── Save report ───────────────────────────────────────────────────────
    report_path = OUT_DIR / 'icesat2_validation_report.json'
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\n  Report saved → {report_path}")

    # ── Save point CSV for QGIS inspection ───────────────────────────────
    df['filled_elev']   = filled_elev
    df['original_elev'] = original_elev
    df['error_m']       = filled_elev - ref
    df['is_void']       = is_void
    csv_path = OUT_DIR / 'icesat2_validation_points.csv'
    df.to_csv(str(csv_path), index=False)
    print(f"  Points CSV  → {csv_path}  (load in QGIS to see spatial pattern)")

    # ── Plots ─────────────────────────────────────────────────────────────
    make_plots(df, filled_elev, original_elev, is_void,
               OUT_DIR / 'icesat2_validation_plot.png')


if __name__ == '__main__':
    main()
