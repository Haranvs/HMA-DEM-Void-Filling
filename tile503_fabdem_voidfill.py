#!/usr/bin/env python3
"""
tile503_fabdem_voidfill.py
===========================
Downloads FABDEM tiles for HMA tile-503, aligns to HMA grid,
runs DSF+FABDEM and GBM+FABDEM void fill, validates vs ICeSat-2 EGM2008.

FABDEM datum : EGM2008 orthometric (same as Copernicus) — NO conversion needed.
FABDEM source: University of Bristol open data repository (free, no login)
               https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4yt1gf/

USAGE (CMD):
  cd "C:\\Users\\Dr Divyesh Varade\\Downloads"
  set PYTHONIOENCODING=utf-8
  "...venv\\Scripts\\python.exe" tile503_fabdem_voidfill.py
"""
from __future__ import annotations
import gc, csv, zipfile, warnings, h5py
from pathlib import Path
import numpy as np
import requests
from scipy.ndimage import gaussian_filter, uniform_filter, distance_transform_edt
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.warp import reproject as rio_reproject, Resampling
from rasterio.transform import rowcol as rio_rowcol
import pyproj
from pyproj import Transformer
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).resolve().parent
EGM_DIR = BASE / 'IITJ_tile503_EGM08'
ICE_DIR = EGM_DIR / 'icesat2_503'
S2_DIR  = EGM_DIR / 'sentinel2_503'
FAB_DIR = EGM_DIR / 'fabdem_tiles'
FAB_DIR.mkdir(exist_ok=True)

HMA_TIF     = EGM_DIR / 'tile503_HMA_EGM08.tif'
FABDEM_TIF  = EGM_DIR / 'tile503_FABDEM_aligned.tif'
DSF_FAB_TIF = EGM_DIR / 'tile503_DSF_FABDEM_EGM08.tif'
GBM_FAB_TIF = EGM_DIR / 'tile503_GBM_FABDEM_EGM08.tif'

# ── Constants ──────────────────────────────────────────────────────────────────
TILE_BBOX   = (76.837, 31.684, 77.992, 32.638)   # W S E N
NODATA      = -9999.0
MSRM_MIN    = 8
BEAMS       = ['gt1l','gt1r','gt2l','gt2r','gt3l','gt3r']

# Bristol FABDEM V1-2 repository
# Files are 10°×10° bundles: N30E070-N40E080_FABDEM_V1-2.zip
FABDEM_BASE  = 'https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4ew3sn'
FABDEM_VER   = 'V1-2'


# ── FABDEM download ────────────────────────────────────────────────────────────
def _tile_tag(lat, lon):
    """1°×1° tile tag, e.g. N31E076."""
    ns = 'N' if lat >= 0 else 'S'
    ew = 'E' if lon >= 0 else 'W'
    return f'{ns}{abs(lat):02d}{ew}{abs(lon):03d}'


def _bundle_name(lat, lon):
    """10°×10° bundle name covering the 1°×1° tile at (lat, lon)."""
    lat0 = int(np.floor(lat / 10)) * 10
    lon0 = int(np.floor(lon / 10)) * 10
    lat1, lon1 = lat0 + 10, lon0 + 10
    ns0 = 'N' if lat0 >= 0 else 'S'; ew0 = 'E' if lon0 >= 0 else 'W'
    ns1 = 'N' if lat1 >= 0 else 'S'; ew1 = 'E' if lon1 >= 0 else 'W'
    return (f'{ns0}{abs(lat0):02d}{ew0}{abs(lon0):03d}'
            f'-{ns1}{abs(lat1):02d}{ew1}{abs(lon1):03d}'
            f'_FABDEM_{FABDEM_VER}')


def download_fabdem(bbox, out_dir):
    """Download FABDEM 1°×1° tiles covering bbox from Bristol repository.

    Bristol distributes 10°×10° bundle zips.  We download each bundle once,
    extract only the needed 1°×1° TIFs, then delete the bundle zip.
    """
    wmin, smin, emax, nmax = bbox
    lat_range = range(int(np.floor(smin)), int(np.ceil(nmax)))
    lon_range = range(int(np.floor(wmin)), int(np.ceil(emax)))

    # Group tiles by bundle to avoid downloading the same bundle twice
    bundles: dict[str, list] = {}
    for lat in lat_range:
        for lon in lon_range:
            bname = _bundle_name(lat, lon)
            bundles.setdefault(bname, []).append((lat, lon))

    tif_paths = []
    for bname, tiles in bundles.items():
        zip_url = f'{FABDEM_BASE}/{bname}.zip'
        zip_p   = out_dir / f'{bname}.zip'

        # Check if all tiles for this bundle already extracted
        needed = []
        for lat, lon in tiles:
            tag   = _tile_tag(lat, lon)
            tif_p = out_dir / f'{tag}_FABDEM_{FABDEM_VER}.tif'
            if tif_p.exists():
                print(f'  Already exists: {tif_p.name}')
                tif_paths.append(tif_p)
            else:
                needed.append((lat, lon, tag, tif_p))

        if not needed:
            continue

        # Download bundle zip
        print(f'  Downloading bundle {bname}.zip  (~1-2 GB) ...', flush=True)
        try:
            r = requests.get(zip_url, timeout=600, stream=True)
            r.raise_for_status()
            downloaded_bytes = 0
            with open(str(zip_p), 'wb') as f:
                for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                    f.write(chunk)
                    downloaded_bytes += len(chunk)
                    if downloaded_bytes % (100 << 20) == 0:
                        print(f'    ... {downloaded_bytes // (1<<20)} MB', flush=True)
            sz = zip_p.stat().st_size / 1e6
            print(f'    Downloaded {sz:.0f} MB  →  extracting needed tiles ...')
        except Exception as e:
            print(f'    FAILED to download bundle: {e}')
            if zip_p.exists(): zip_p.unlink()
            continue

        # Extract only needed 1°×1° TIFs
        try:
            with zipfile.ZipFile(str(zip_p), 'r') as z:
                all_names = z.namelist()
                for lat, lon, tag, tif_p in needed:
                    matches = [n for n in all_names
                               if tag in n and n.lower().endswith('.tif')]
                    if not matches:
                        print(f'    WARNING: {tag} not found in bundle')
                        continue
                    member = matches[0]
                    data_bytes = z.read(member)
                    tif_p.write_bytes(data_bytes)
                    sz2 = tif_p.stat().st_size / 1e6
                    print(f'    Extracted: {tif_p.name}  ({sz2:.0f} MB)')
                    tif_paths.append(tif_p)
        except Exception as e:
            print(f'    FAILED to extract: {e}')
        finally:
            if zip_p.exists():
                zip_p.unlink()
                print(f'    Bundle zip deleted to save space.')

    return tif_paths


# ── Mosaic + align to HMA grid ─────────────────────────────────────────────────
def mosaic_and_align(src_paths, ref_tif, dst_tif):
    """Mosaic FABDEM tiles and warp to HMA tile-503 grid."""
    print(f'  Mosaicking {len(src_paths)} FABDEM tile(s) ...')
    src_files = [rasterio.open(str(p)) for p in src_paths]
    mosaic, mosaic_tf = rio_merge(src_files)
    mosaic_crs = src_files[0].crs
    mosaic_nd  = src_files[0].nodata
    for f in src_files: f.close()

    data = mosaic[0].astype('float32')
    if mosaic_nd is not None:
        data[data == mosaic_nd] = np.nan
    data[~np.isfinite(data)] = np.nan

    print(f'  Mosaic: {data.shape}  range {np.nanmin(data):.0f}–{np.nanmax(data):.0f} m')
    print(f'  Reprojecting to HMA grid ...')

    with rasterio.open(str(ref_tif)) as ref:
        ref_tf  = ref.transform
        ref_crs = ref.crs
        H, W    = ref.height, ref.width

    out = np.full((H, W), np.nan, 'float32')
    rio_reproject(data, out,
                  src_transform=mosaic_tf, src_crs=mosaic_crs,
                  dst_transform=ref_tf,    dst_crs=ref_crs,
                  resampling=Resampling.bilinear,
                  src_nodata=np.nan, dst_nodata=np.nan)

    valid_pct = np.isfinite(out).mean() * 100
    print(f'  Aligned: valid={valid_pct:.1f}%  '
          f'range={np.nanmin(out):.0f}–{np.nanmax(out):.0f} m')

    save_arr = np.where(np.isfinite(out), out, NODATA).astype('float32')
    meta = {'driver':'GTiff','dtype':'float32','nodata':NODATA,
            'width':W,'height':H,'count':1,'crs':ref_crs,'transform':ref_tf,
            'compress':'deflate','tiled':True,'blockxsize':512,'blockysize':512}
    with rasterio.open(str(dst_tif), 'w', **meta) as dst:
        dst.write(save_arr, 1)
    print(f'  Saved: {dst_tif.name}  ({dst_tif.stat().st_size/1e6:.0f} MB)')
    return out


# ── ICeSat-2 extraction ────────────────────────────────────────────────────────
def extract_icesat2():
    files = sorted(ICE_DIR.glob('*.h5'))
    if not files:
        raise FileNotFoundError(f'No .h5 files in {ICE_DIR}')
    try:
        t = Transformer.from_crs('EPSG:4979', 'EPSG:9518', always_xy=True)
        _, _, h_test = t.transform(77.0, 32.0, 4000.0)
        assert abs(h_test - 4000) > 5
        xformer = t; print('  EGM2008 transformer ready')
    except Exception as e:
        print(f'  WARNING: EGM2008 failed ({e}), using ellipsoidal h')
        xformer = None

    tw, ts, te, tn = TILE_BBOX
    lons, lats, hs = [], [], []
    for fp in files:
        try:
            with h5py.File(str(fp), 'r') as f:
                for beam in BEAMS:
                    if beam not in f: continue
                    seg = f[beam].get('land_ice_segments')
                    if seg is None: continue
                    try:
                        lon  = seg['longitude'][:]
                        lat  = seg['latitude'][:]
                        h    = seg['h_li'][:]
                        sig  = seg['h_li_sigma'][:]
                        qsum = seg['atl06_quality_summary'][:]
                        mask = ((lon>=tw)&(lon<=te)&(lat>=ts)&(lat<=tn)&
                                (h>-500)&(h<9000)&(sig>0)&(sig<20)&(qsum==0))
                        fit = seg.get('fit_statistics',{})
                        if 'n_fit_photons' in fit:
                            mask &= fit['n_fit_photons'][:]>=MSRM_MIN
                        if mask.sum()==0: continue
                        lons.append(lon[mask]); lats.append(lat[mask])
                        hs.append(h[mask])
                    except Exception: continue
        except Exception: continue

    lon_a = np.concatenate(lons); lat_a = np.concatenate(lats)
    h_a   = np.concatenate(hs)
    h_egm = xformer.transform(lon_a,lat_a,h_a)[2] if xformer else h_a
    print(f'  {len(h_egm):,} ATL06 EGM2008 points')
    return lon_a, lat_a, h_egm.astype('f4')


# ── Utilities ──────────────────────────────────────────────────────────────────
def fill_nearest(arr):
    bad = ~np.isfinite(arr)
    if not bad.any(): return arr.astype('f4')
    _, idx = distance_transform_edt(bad, return_indices=True)
    out = arr.copy(); out[bad] = arr[idx[0][bad], idx[1][bad]]
    return out.astype('f4')


def compute_terrain(dem):
    f   = np.where(np.isfinite(dem), dem, 0.0)
    dy, dx = np.gradient(f, 8.0)
    slope  = np.arctan(np.sqrt(dx**2+dy**2)).astype('f4')
    aspect = np.arctan2(-dx, dy)
    tpi11  = (f - uniform_filter(f, 11)).astype('f4')
    tpi51  = (f - uniform_filter(f, 51)).astype('f4')
    tri5   = uniform_filter(np.sqrt(dx**2+dy**2), 5).astype('f4')
    d2y = np.gradient(np.gradient(f,8.,axis=0),8.,axis=0)
    d2x = np.gradient(np.gradient(f,8.,axis=1),8.,axis=1)
    return dict(slope=slope, asp_cos=np.cos(aspect).astype('f4'),
                asp_sin=np.sin(aspect).astype('f4'),
                tpi11=tpi11, tpi51=tpi51, tri5=tri5,
                curv=(d2y+d2x).astype('f4'))


def load_s2():
    bands = []
    for b in ('B03','B04','B08','B11','B12'):
        p = S2_DIR / f'{b}.tif'
        if p.exists():
            with rasterio.open(str(p)) as src:
                arr = src.read(1).astype('f4')
                nd  = src.nodata
            if nd is not None: arr[arr==nd]=0.
            arr[~np.isfinite(arr)]=0.
        else:
            arr = None
        bands.append(arr)
    return bands


def save_tif(arr, path, ref_tif):
    with rasterio.open(str(ref_tif)) as ref:
        meta = ref.meta.copy()
    meta.update(dtype='float32', nodata=NODATA, compress='deflate',
                tiled=True, blockxsize=512, blockysize=512)
    out = np.where(np.isfinite(arr), arr, NODATA).astype('f4')
    with rasterio.open(str(path), 'w', **meta) as dst:
        dst.write(out, 1)
    print(f'  Saved: {path.name}  ({path.stat().st_size/1e6:.0f} MB)')


# ── DSF ────────────────────────────────────────────────────────────────────────
def dsf(hma, ref, sigma=50):
    valid = np.isfinite(hma)
    d = np.where(valid, hma-ref, 0.).astype('f4')
    w = valid.astype('f4')
    ds = gaussian_filter(d, sigma); ws = gaussian_filter(w, sigma)
    di = np.where(ws>1e-6, ds/ws, 0.)
    res = hma.copy(); res[~valid] = ref[~valid]+di[~valid]
    return res.astype('f4')


# ── GBM (trained on ICeSat-2 points — same as main pipeline) ──────────────────
def gbm_fill(hma, ref, lon_grid, lat_grid, terrain, s2_bands,
             ice_lon, ice_lat, ice_h, strip_h=200):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from rasterio.transform import rowcol as rrc

    H, W  = hma.shape
    void  = ~np.isfinite(hma)
    ref_f = fill_nearest(ref)

    # Build full feature grid (used for inference)
    feat_arrs = [lon_grid, lat_grid, ref_f,
                 terrain['slope'], terrain['asp_cos'], terrain['asp_sin'],
                 terrain['tpi11'], terrain['tpi51'], terrain['tri5'],
                 terrain['curv']]
    for b in s2_bands:
        feat_arrs.append(b if b is not None else np.zeros((H,W),'f4'))

    # Sample features at ICeSat-2 locations
    with rasterio.open(str(HMA_TIF)) as src:
        tf      = src.transform
        src_crs = src.crs

    geo_crs = pyproj.CRS.from_epsg(4326)
    proj    = Transformer.from_crs(geo_crs, src_crs, always_xy=True)
    xs, ys  = proj.transform(ice_lon, ice_lat)
    rows, cols = rrc(tf, xs, ys)
    rows = np.asarray(rows,int); cols = np.asarray(cols,int)
    inside = (rows>=0)&(rows<H)&(cols>=0)&(cols<W)

    X_tr = np.stack([a[rows[inside],cols[inside]] for a in feat_arrs],axis=1)
    y_tr = ice_h[inside].astype('f4')
    ok   = np.isfinite(X_tr).all(axis=1) & np.isfinite(y_tr)
    X_tr = X_tr[ok]; y_tr = y_tr[ok]
    print(f'    GBM training on {len(y_tr):,} ICeSat-2 pts, '
          f'{X_tr.shape[1]} features')

    mdl = HistGradientBoostingRegressor(
        max_iter=400, max_leaf_nodes=63, learning_rate=0.05,
        min_samples_leaf=20, random_state=42)
    mdl.fit(X_tr, y_tr)

    # Strip-by-strip inference in voids only
    result = hma.copy()
    for r0 in range(0, H, strip_h):
        r1  = min(r0+strip_h, H)
        v_s = void[r0:r1]
        if not v_s.any(): continue
        X_s = np.stack([a[r0:r1].ravel() for a in feat_arrs],axis=1).astype('f4')
        p_s = mdl.predict(X_s).reshape(r1-r0, W).astype('f4')
        for rr in range(r0, r1):
            vm = void[rr]
            result[rr,vm] = p_s[rr-r0,vm]
        if r0 % 2000 == 0:
            print(f'    Inference {r0/H*100:.0f}% ...', end='\r', flush=True)
    print()
    return result.astype('f4')


# ── Validation ─────────────────────────────────────────────────────────────────
def sample_dem_at_points(tif_path, lons, lats):
    geo_crs = pyproj.CRS.from_epsg(4326)
    with rasterio.open(str(tif_path)) as src:
        src_crs = src.crs; tf = src.transform
        H,W = src.height, src.width
        nd  = src.nodata if src.nodata is not None else NODATA
        data = src.read(1).astype('f8')
    if src_crs is None:
        return np.full(len(lons), np.nan)
    proj = Transformer.from_crs(geo_crs, src_crs, always_xy=True)
    xs,ys = proj.transform(lons,lats)
    rows,cols = rio_rowcol(tf,xs,ys)
    rows=np.asarray(rows,int); cols=np.asarray(cols,int)
    inside=(rows>=0)&(rows<H)&(cols>=0)&(cols<W)
    out=np.full(len(lons),np.nan,'f8')
    if inside.any():
        v=data[rows[inside],cols[inside]]
        v[(v==nd)|~np.isfinite(v)]=np.nan
        out[inside]=v
    return out


def metrics(pred, ref):
    mask = np.isfinite(pred)&np.isfinite(ref)
    n=int(mask.sum())
    if n==0: return dict(n=0,ME=np.nan,MAE=np.nan,RMSE=np.nan,
                         STD=np.nan,NMAD=np.nan,R2=np.nan)
    d=pred[mask].astype('f8')-ref[mask].astype('f8')
    me=float(np.mean(d)); mae=float(np.mean(np.abs(d)))
    rmse=float(np.sqrt(np.mean(d**2))); std=float(np.std(d))
    nmad=float(1.4826*np.median(np.abs(d-np.median(d))))
    ss=float(np.sum((ref[mask]-ref[mask].mean())**2))
    r2=float(1-np.sum(d**2)/ss) if ss>0 else np.nan
    return dict(n=n,ME=me,MAE=mae,RMSE=rmse,STD=std,NMAD=nmad,R2=r2)


# ── Build lon/lat grids ────────────────────────────────────────────────────────
def build_lon_lat_grids():
    with rasterio.open(str(HMA_TIF)) as src:
        tf=src.transform; crs=src.crs; H,W=src.height,src.width
    geo_crs = pyproj.CRS.from_epsg(4326)
    t = Transformer.from_crs(crs, geo_crs, always_xy=True)
    rr,cc = np.mgrid[0:H,0:W]
    xs = tf.c + (cc+0.5)*tf.a
    ys = tf.f + (rr+0.5)*tf.e
    lons,lats = t.transform(xs.ravel(), ys.ravel())
    return lons.reshape(H,W).astype('f4'), lats.reshape(H,W).astype('f4')


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print('='*72)
    print('  HMA Tile-503  FABDEM Void Fill  (EGM2008)')
    print('='*72)

    # ── STEP 1: Download FABDEM ────────────────────────────────────────────────
    print('\n-- STEP 1: Download FABDEM tiles --')
    if FABDEM_TIF.exists():
        print(f'  Already aligned: {FABDEM_TIF.name}')
        with rasterio.open(str(FABDEM_TIF)) as src:
            fab = src.read(1).astype('f4')
            nd  = src.nodata if src.nodata is not None else NODATA
        fab[fab==nd]=np.nan
        print(f'  FABDEM range: {np.nanmin(fab):.0f}–{np.nanmax(fab):.0f} m  '
              f'valid={np.isfinite(fab).mean()*100:.1f}%')
    else:
        tile_paths = download_fabdem(TILE_BBOX, FAB_DIR)
        if not tile_paths:
            raise RuntimeError('No FABDEM tiles downloaded. Check internet connection.')
        fab = mosaic_and_align(tile_paths, HMA_TIF, FABDEM_TIF)

    # ── STEP 2: Datum check ───────────────────────────────────────────────────
    print('\n-- STEP 2: Datum check --')
    print('  FABDEM is built on Copernicus GLO-30 with buildings/vegetation removed.')
    print('  Vertical datum: EGM2008 orthometric — same as Copernicus.')
    print('  No datum conversion needed.')
    if (EGM_DIR/'tile503_COP_aligned.tif').exists():
        with rasterio.open(str(EGM_DIR/'tile503_COP_aligned.tif')) as src:
            cop = src.read(1).astype('f4')
            nd  = src.nodata if src.nodata is not None else NODATA
        cop[cop==nd]=np.nan
        diff = fab - cop
        common = np.isfinite(diff)
        print(f'  FABDEM vs Copernicus (common pixels={common.sum():,}):')
        print(f'    Mean diff = {np.nanmean(diff):.2f} m  '
              f'Std = {np.nanstd(diff):.2f} m  '
              f'(should be small, ~0-2m — veg/building removal)')
        del cop; gc.collect()

    # ── STEP 3: Load HMA + ICeSat-2 ──────────────────────────────────────────
    print('\n-- STEP 3: Load HMA + ICeSat-2 --')
    with rasterio.open(str(HMA_TIF)) as src:
        hma = src.read(1).astype('f4')
        nd  = src.nodata if src.nodata is not None else NODATA
    hma[hma==nd]=np.nan; hma[~np.isfinite(hma)]=np.nan
    print(f'  HMA: void={np.isnan(hma).mean()*100:.1f}%  '
          f'elev={np.nanmin(hma):.0f}–{np.nanmax(hma):.0f} m')

    ice_lon, ice_lat, ice_h = extract_icesat2()

    # ── STEP 4: DSF + FABDEM ─────────────────────────────────────────────────
    print('\n-- STEP 4: DSF + FABDEM --')
    if DSF_FAB_TIF.exists():
        print(f'  Already exists: {DSF_FAB_TIF.name}')
    else:
        fab_filled = fill_nearest(fab)
        dsf_out = dsf(hma, fab_filled)
        save_tif(dsf_out, DSF_FAB_TIF, HMA_TIF)
        del dsf_out, fab_filled; gc.collect()

    # ── STEP 5: GBM + FABDEM ─────────────────────────────────────────────────
    print('\n-- STEP 5: GBM + FABDEM (trained on ICeSat-2) --')
    if GBM_FAB_TIF.exists():
        print(f'  Already exists: {GBM_FAB_TIF.name}')
    else:
        print('  Building coordinate grids ...')
        lon_grid, lat_grid = build_lon_lat_grids()
        print('  Computing terrain features from FABDEM ...')
        terrain = compute_terrain(fab)
        print('  Loading Sentinel-2 bands ...')
        s2 = load_s2()
        print('  Running GBM ...')
        gbm_out = gbm_fill(hma, fab, lon_grid, lat_grid, terrain, s2,
                           ice_lon, ice_lat, ice_h)
        save_tif(gbm_out, GBM_FAB_TIF, HMA_TIF)
        del gbm_out, lon_grid, lat_grid, terrain, s2; gc.collect()

    # ── STEP 6: Validate all methods vs ICeSat-2 ─────────────────────────────
    print('\n-- STEP 6: Validation vs ICeSat-2 EGM2008 --')
    hma_at_ice = sample_dem_at_points(HMA_TIF, ice_lon, ice_lat)
    void_mask  = ~np.isfinite(hma_at_ice)

    methods = [
        ('DSF+FABDEM', DSF_FAB_TIF),
        ('GBM+FABDEM', GBM_FAB_TIF),
    ]
    # Include existing methods if present
    for tag, p in [
        ('DSF+ALOS',  EGM_DIR/'tile503_DSF_ALOS_EGM08.tif'),
        ('GBM+ALOS',  EGM_DIR/'tile503_GBM_ALOS_EGM08.tif'),
        ('DSF+COP',   EGM_DIR/'tile503_DSF_COP_EGM08.tif'),
        ('GBM+COP',   EGM_DIR/'tile503_GBM_COP_EGM08.tif'),
    ]:
        if p.exists(): methods.append((tag, p))

    results = []
    for tag, tif in methods:
        h_dem = sample_dem_at_points(tif, ice_lon, ice_lat)
        # Void pixels only
        vm = void_mask & np.isfinite(h_dem)
        m  = metrics(h_dem[vm], ice_h[vm])
        m['name'] = tag
        results.append(m)
        print(f'  {tag:<14}: N={m["n"]:>7,}  ME={m["ME"]:>+6.2f}m  '
              f'MAE={m["MAE"]:>6.2f}m  RMSE={m["RMSE"]:>7.2f}m  '
              f'NMAD={m["NMAD"]:>6.2f}m  R²={m["R2"]:.4f}')

    # ── Summary table ──────────────────────────────────────────────────────────
    print(f'\n{"="*78}')
    print('  Full-Tile Validation — ICeSat-2 EGM2008  (VOID pixels only)')
    print(f'{"="*78}')
    print(f'  {"Method":<14} {"N":>8} {"ME(m)":>7} {"MAE(m)":>8} '
          f'{"RMSE(m)":>9} {"NMAD(m)":>9} {"R2":>7}')
    print('  '+'-'*72)
    for r in sorted(results, key=lambda x: x['MAE']):
        print(f'  {r["name"]:<14} {r["n"]:>8,} {r["ME"]:>+7.2f} {r["MAE"]:>8.2f} '
              f'{r["RMSE"]:>9.2f} {r["NMAD"]:>9.2f} {r["R2"]:>7.4f}')
    print('='*78)

    # ── CSV ───────────────────────────────────────────────────────────────────
    csv_p = EGM_DIR / 'tile503_validation_all_methods.csv'
    with open(str(csv_p),'w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name','n','ME','MAE','RMSE','STD','NMAD','R2'])
        w.writeheader(); w.writerows(results)
    print(f'\n  CSV → {csv_p}')
    print('Done.')


if __name__ == '__main__':
    main()
