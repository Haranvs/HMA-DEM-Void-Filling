#!/usr/bin/env python3
"""
IIT Jammu Region — Void Fill: DSF + GBM with ALOS reference
=============================================================
Tile-468: 12500×12500, 8m, WGS84 bbox W=74.571 S=32.405 E=75.759 N=33.375
          Pir Panjal / lower Himalayas near Jammu, 87.6% void

STEP 0: Auto-downloads all missing inputs
  • ALOS AW3D30  — OpenTopography API (automatic, key in OPENTOPO_KEY env)
  • Sentinel-2   — Microsoft Planetary Computer STAC (automatic, no auth needed)
  • ICESat-2     — NASA Earthdata via earthaccess (needs your Earthdata login)

STEP 1: DSF  + ALOS → tile468_DSF_ALOS.tif
STEP 2: GBM-15 + ALOS → tile468_GBM15_ALOS.tif   (only if ICESat-2 available)
STEP 3: GBM-20 + ALOS → tile468_GBM20_ALOS.tif   (only if S2 + ICESat-2 available)

USAGE:
  Works on Mac, Windows, Linux. Place HMA tile-468.tif in same folder as script.

  MAC / LINUX:
    cd /path/to/IITJ
    source .venv312/bin/activate
    export OPENTOPO_KEY=df54f0105307e5912413b484f7099780
    export EARTHDATA_USERNAME=your_username
    export EARTHDATA_PASSWORD=your_password
    python tile468_jammu_void_fill.py

  WINDOWS (Command Prompt):
    cd C:/path/to/IITJ
    .venv312/Scripts/activate.bat
    set OPENTOPO_KEY=df54f0105307e5912413b484f7099780
    set EARTHDATA_USERNAME=your_username
    set EARTHDATA_PASSWORD=your_password
    python tile468_jammu_void_fill.py

  WINDOWS (PowerShell):
    cd C:/path/to/IITJ
    .venv312/Scripts/Activate.ps1
    $env:OPENTOPO_KEY="df54f0105307e5912413b484f7099780"
    $env:EARTHDATA_USERNAME="your_username"
    $env:EARTHDATA_PASSWORD="your_password"
    python tile468_jammu_void_fill.py

  Free Earthdata account: https://urs.earthdata.nasa.gov/users/new
"""
from __future__ import annotations
import os, sys, gc, time, warnings, tempfile
from pathlib import Path
import numpy as np
import requests
warnings.filterwarnings('ignore')

# ── Paths: auto-detected (same folder as this script — works Mac + Windows) ───
BASE    = Path(__file__).resolve().parent
HMA     = BASE / 'HMA_DEM8m_MOS_20170716_tile-468.tif'
ICE_DIR = BASE / 'icesat2_468'        # separate folder from tile-503 ICESat-2
S2_DIR  = BASE / 'data_s2_tile468'

ALOS_RAW   = BASE / 'tile468_ALOS_raw.tif'
ALOS_TIF   = BASE / 'tile468_ALOS.tif'
DSF_OUT    = BASE / 'tile468_DSF_ALOS.tif'
GBM15_OUT  = BASE / 'tile468_GBM15_ALOS.tif'
GBM20_OUT  = BASE / 'tile468_GBM20_ALOS.tif'

OPENTOPO_KEY = os.environ.get('OPENTOPO_KEY', 'demoapikeyot2022')

# ── Core imports ──────────────────────────────────────────────────────────────
import rasterio
from rasterio.warp import (reproject as rio_reproject, transform as rio_transform,
                            transform_bounds)
from rasterio.enums import Resampling
from rasterio.transform import rowcol as rio_rowcol
from scipy.ndimage import (gaussian_filter, distance_transform_edt,
                            uniform_filter, zoom, sobel)
from sklearn.ensemble import HistGradientBoostingRegressor
import h5py, pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════
def fill_nan_nearest(a):
    a = np.asarray(a, 'float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')


def load_aligned(src_path, T, C, H, W, res=Resampling.bilinear, nodata=None):
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(str(src_path)) as s:
        nd = nodata if nodata is not None else s.nodata
        rio_reproject(rasterio.band(s, 1), out,
                      src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=C,
                      resampling=res, src_nodata=nd, dst_nodata=np.nan)
    return out


def save_tif(arr, T, C, H, W, path):
    with rasterio.open(str(path), 'w', driver='GTiff',
                       height=H, width=W, count=1, dtype='float32',
                       crs=C, transform=T, nodata=np.nan,
                       compress='deflate', predictor=3) as dst:
        dst.write(arr.astype('float32'), 1)
    print(f'  Saved: {path.name}  ({path.stat().st_size/1e6:.0f} MB)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0-A: Download HMA tile-468 if missing (NSIDC via earthaccess)
# ═══════════════════════════════════════════════════════════════════════════════
HMA_URL = ('https://n5eil01u.ecs.nsidc.org/MEASURES/HDMA8M.001/'
           '2017.07.16/HMA_DEM8m_MOS_20170716_tile-468.tif')

def download_hma():
    if HMA.exists():
        print(f'  HMA tile-468 already present: {HMA.name}  '
              f'({HMA.stat().st_size/1e6:.0f} MB)')
        return

    print('  HMA tile-468.tif not found.')
    print('  Trying download from NSIDC (needs NASA Earthdata account)...')

    try:
        import earthaccess
    except ImportError:
        _hma_manual_instructions()
        raise RuntimeError('pip install earthaccess  then re-run.')

    uname = os.environ.get('EARTHDATA_USERNAME')
    pword = os.environ.get('EARTHDATA_PASSWORD')
    try:
        if uname and pword:
            earthaccess.login(strategy='environment')
        else:
            earthaccess.login(strategy='interactive')
    except Exception as e:
        _hma_manual_instructions()
        raise RuntimeError(
            f'Earthdata login failed (likely network/firewall issue): {e}\n'
            f'See manual copy instructions above.')

    try:
        session = earthaccess.get_requests_https_session()
        print(f'  Downloading {HMA_URL.split("/")[-1]} (~66 MB)...')
        r = session.get(HMA_URL, stream=True, timeout=600)
        if r.status_code != 200:
            _hma_manual_instructions()
            raise RuntimeError(f'Download failed HTTP {r.status_code}.')
        total = 0
        with open(str(HMA), 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); total += len(chunk)
                print(f'\r    {total/1e6:.0f} MB', end='', flush=True)
        print(f'\n  Saved: {HMA.name} ({total/1e6:.0f} MB)')
    except Exception as e:
        if HMA.exists(): HMA.unlink()
        _hma_manual_instructions()
        raise RuntimeError(f'HMA download failed: {e}')


def _hma_manual_instructions():
    print()
    print('  ╔══════════════════════════════════════════════════════════════╗')
    print('  ║  MANUAL COPY REQUIRED (network blocked or no Earthdata)     ║')
    print('  ╠══════════════════════════════════════════════════════════════╣')
    print('  ║  The file already exists on the Mac at:                     ║')
    print('  ║    /Users/haranvs/Downloads/IITJ/                          ║')
    print('  ║    HMA_DEM8m_MOS_20170716_tile-468.tif  (66 MB)            ║')
    print('  ║                                                              ║')
    print('  ║  Copy it to this Windows folder via USB or Google Drive:    ║')
    print(f' ║    {str(BASE):<56}  ║')
    print('  ║                                                              ║')
    print('  ║  Then re-run:  python tile468_jammu_void_fill.py            ║')
    print('  ╚══════════════════════════════════════════════════════════════╝')
    print()


def load_hma():
    download_hma()   # no-op if file already exists
    if not HMA.exists():
        raise FileNotFoundError(f'HMA download failed — {HMA} still missing.')
    with rasterio.open(str(HMA)) as s:
        T, C, H, W = s.transform, s.crs, s.height, s.width
        hma = s.read(1).astype('float32'); nd = s.nodata
    hma[(hma < -500) | (hma > 9000)] = np.nan
    if nd is not None: hma[hma == nd] = np.nan
    bbox = transform_bounds(C, 'EPSG:4326', *rasterio.open(str(HMA)).bounds)
    pct_void = np.isnan(hma).mean()
    print(f'HMA tile-468: {H}×{W}  void={pct_void:.1%}  '
          f'elev={np.nanmin(hma):.0f}–{np.nanmax(hma):.0f}m')
    print(f'  bbox WGS84: W={bbox[0]:.3f} S={bbox[1]:.3f} E={bbox[2]:.3f} N={bbox[3]:.3f}')
    return hma, T, C, H, W, bbox


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0-B: Download ALOS AW3D30 (OpenTopography)
# ═══════════════════════════════════════════════════════════════════════════════
def download_alos(bbox):
    if ALOS_TIF.exists():
        print(f'  ALOS already cached: {ALOS_TIF.name}'); return
    if not ALOS_RAW.exists():
        wmin, smin, emax, nmax = bbox
        url = (
            'https://portal.opentopography.org/API/globaldem'
            f'?demtype=AW3D30&south={smin-0.1:.4f}&north={nmax+0.1:.4f}'
            f'&west={wmin-0.1:.4f}&east={emax+0.1:.4f}&outputFormat=GTiff'
            f'&API_Key={OPENTOPO_KEY}'
        )
        print(f'  Downloading ALOS AW3D30 for tile-468...')
        try:
            r = requests.get(url, timeout=300, stream=True)
        except Exception as e:
            print(f'  WARNING: ALOS download failed (network issue): {e}')
            print('  DSF will use ALOS=0 fallback. Copy tile468_ALOS.tif from Mac if available.')
            return
        if r.status_code != 200:
            print(f'  WARNING: OpenTopography {r.status_code} — ALOS skipped.')
            return
        total = 0
        with open(str(ALOS_RAW), 'wb') as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); total += len(chunk)
                print(f'\r    {total/1e6:.1f} MB downloaded', end='', flush=True)
        print()
        print(f'  Raw ALOS: {ALOS_RAW.name} ({total/1e6:.1f} MB)')


def align_alos(T, C, H, W):
    if ALOS_TIF.exists():
        print(f'  ALOS aligned already: {ALOS_TIF.name}'); return
    if not ALOS_RAW.exists():
        print()
        print('  ╔══════════════════════════════════════════════════════════════╗')
        print('  ║  ALOS file missing — internet blocked on this PC            ║')
        print('  ╠══════════════════════════════════════════════════════════════╣')
        print('  ║  On your MAC, open Terminal and run:                        ║')
        print('  ║                                                              ║')
        print('  ║    cd /Users/haranvs/Downloads/IITJ                        ║')
        print('  ║    source .venv312/bin/activate                             ║')
        print('  ║    export OPENTOPO_KEY=df54f0105307e5912413b484f7099780     ║')
        print('  ║    python - <<EOF                                           ║')
        print('  ║    import requests                                          ║')
        print('  ║    url = ("https://portal.opentopography.org/API/globaldem' ║')
        print('  ║            "?demtype=AW3D30&south=32.30&north=33.48"        ║')
        print('  ║            "&west=74.47&east=75.86&outputFormat=GTiff"      ║')
        print('  ║            "&API_Key=df54f0105307e5912413b484f7099780")     ║')
        print('  ║    r = requests.get(url, timeout=300)                       ║')
        print('  ║    open("tile468_ALOS_raw.tif","wb").write(r.content)       ║')
        print('  ║    EOF                                                      ║')
        print('  ║                                                              ║')
        print('  ║  Then copy tile468_ALOS_raw.tif to this Windows folder.    ║')
        print('  ║  Re-run this script — alignment will finish automatically.  ║')
        print('  ╚══════════════════════════════════════════════════════════════╝')
        print()
        raise SystemExit('Stopping: copy tile468_ALOS_raw.tif from Mac then re-run.')
    print(f'  Aligning ALOS to 8m HMA Albers grid...')
    alos = load_aligned(ALOS_RAW, T, C, H, W, Resampling.bilinear)
    alos[(alos < -500) | (alos > 9000)] = np.nan
    alos = fill_nan_nearest(alos)
    save_tif(alos, T, C, H, W, ALOS_TIF)
    print(f'  ALOS range: {alos.min():.0f}–{alos.max():.0f}m')
    del alos; gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0-C: Download Sentinel-2 (Microsoft Planetary Computer STAC)
# ═══════════════════════════════════════════════════════════════════════════════
def download_sentinel2(bbox):
    S2_DIR.mkdir(exist_ok=True)
    needed = {'B03':'S2_B03.tif','B04':'S2_B04.tif','B08':'S2_B08.tif',
              'B11':'S2_B11.tif','B12':'S2_B12.tif'}
    missing = {k:v for k,v in needed.items() if not (S2_DIR/v).exists()}
    if not missing:
        print(f'  Sentinel-2 already downloaded: {list(needed.values())}'); return

    try:
        import pystac_client, planetary_computer
    except ImportError:
        print('  WARNING: pystac_client/planetary_computer not installed.')
        print('    pip install pystac-client planetary-computer')
        print('  Skipping Sentinel-2 — GBM-20 will not run.')
        return

    wmin, smin, emax, nmax = bbox
    print(f'  Searching Sentinel-2 via Planetary Computer...')
    catalog = pystac_client.Client.open(
        'https://planetarycomputer.microsoft.com/api/stac/v1',
        modifier=planetary_computer.sign_inplace
    )

    # Search for least-cloudy S2 scene in summer (best for Himalayan coverage)
    search = catalog.search(
        collections=['sentinel-2-l2a'],
        bbox=[wmin, smin, emax, nmax],
        datetime='2020-05-01/2023-10-31',
        query={'eo:cloud_cover': {'lt': 20}},
        max_items=50
    )
    items = list(search.items())
    if not items:
        # Relax cloud cover
        search = catalog.search(
            collections=['sentinel-2-l2a'],
            bbox=[wmin, smin, emax, nmax],
            datetime='2019-01-01/2023-12-31',
            query={'eo:cloud_cover': {'lt': 60}},
            max_items=50
        )
        items = list(search.items())

    if not items:
        print('  WARNING: No Sentinel-2 scenes found — GBM-20 will not run.')
        return

    # Sort by cloud cover; prefer summer months for snow-free terrain
    def score(item):
        cloud = item.properties.get('eo:cloud_cover', 100)
        month = int(item.datetime.strftime('%m'))
        summer = 1 if 5 <= month <= 10 else 3  # summer penalty is lower
        return cloud * summer
    items.sort(key=score)
    best = items[0]
    cloud = best.properties.get('eo:cloud_cover', '?')
    dt = best.datetime.strftime('%Y-%m-%d')
    print(f'  Best scene: {best.id}  date={dt}  cloud={cloud}%')

    # Band name mapping for Sentinel-2 L2A on Planetary Computer
    pc_band_map = {'B03':'B03','B04':'B04','B08':'B08','B11':'B11','B12':'B12'}

    for band_key, fname in missing.items():
        out_path = S2_DIR / fname
        asset_key = pc_band_map[band_key]
        if asset_key not in best.assets:
            print(f'  WARNING: {asset_key} not in scene assets — skipping')
            continue
        href = best.assets[asset_key].href
        print(f'  Downloading {band_key} ({fname})...')
        with rasterio.open(href) as src:
            meta = src.meta.copy()
            meta.update(driver='GTiff', compress='deflate')
            data = src.read(1)
            with rasterio.open(str(out_path), 'w', **meta) as dst:
                dst.write(data, 1)
        print(f'    Saved: {fname} ({out_path.stat().st_size/1e6:.0f} MB)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0-D: Download ICESat-2 ATL06 (NASA Earthdata via earthaccess)
# ═══════════════════════════════════════════════════════════════════════════════
def download_icesat2(bbox):
    ICE_DIR.mkdir(exist_ok=True)
    existing = list(ICE_DIR.glob('ATL06*.h5'))
    if existing:
        print(f'  ICESat-2: {len(existing)} files already in {ICE_DIR.name}/')
        return True

    try:
        import earthaccess
    except ImportError:
        print('  WARNING: earthaccess not installed (pip install earthaccess)')
        return False

    print(f'  Logging in to NASA Earthdata...')
    print(f'  (Set EARTHDATA_USERNAME + EARTHDATA_PASSWORD env vars to skip prompt)')
    print(f'  Free account: https://urs.earthdata.nasa.gov/users/new\n')

    # Try environment vars first, then interactive
    uname = os.environ.get('EARTHDATA_USERNAME')
    pword = os.environ.get('EARTHDATA_PASSWORD')
    try:
        if uname and pword:
            auth = earthaccess.login(strategy='environment')
        else:
            auth = earthaccess.login(strategy='interactive')
        if not auth.authenticated:
            print('  ERROR: Earthdata authentication failed.')
            return False
    except Exception as e:
        print(f'  ERROR: earthaccess login failed: {e}')
        return False

    wmin, smin, emax, nmax = bbox
    print(f'  Searching ATL06 for bbox ({wmin:.2f},{smin:.2f},{emax:.2f},{nmax:.2f})...')
    try:
        results = earthaccess.search_data(
            short_name='ATL06',
            version='006',
            bounding_box=(wmin, smin, emax, nmax),
            temporal=('2019-01-01', '2023-12-31'),
            count=100
        )
        if not results:
            # Try version 007
            results = earthaccess.search_data(
                short_name='ATL06',
                bounding_box=(wmin, smin, emax, nmax),
                temporal=('2019-01-01', '2023-12-31'),
                count=100
            )
    except Exception as e:
        print(f'  Search failed: {e}'); return False

    if not results:
        print(f'  No ATL06 granules found for this bbox.')
        return False

    print(f'  Found {len(results)} granules — downloading to {ICE_DIR.name}/')
    try:
        downloaded = earthaccess.download(results, local_path=str(ICE_DIR))
        print(f'  Downloaded {len(downloaded)} files')
        return len(downloaded) > 0
    except Exception as e:
        print(f'  Download error: {e}'); return False


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Delta Surface Fill
# ═══════════════════════════════════════════════════════════════════════════════
def dsf_inpaint(delta, void):
    H, W = delta.shape
    COARSE = 125
    ch, cw = H // COARSE, W // COARSE
    coarse = np.full((COARSE, COARSE), np.nan, 'float32')
    for i in range(COARSE):
        for j in range(COARSE):
            v = delta[i*ch:(i+1)*ch, j*cw:(j+1)*cw]
            v = v[np.isfinite(v)]
            if v.size >= max(10, int(0.05 * ch * cw)):
                coarse[i, j] = np.median(v)
    if np.isnan(coarse).all():
        print('  WARNING: all DSF bias blocks are NaN — tile is entirely void in some regions')
        coarse = np.zeros_like(coarse)
    coarse = fill_nan_nearest(coarse)
    coarse = gaussian_filter(coarse, sigma=3.0)
    up = zoom(coarse, (H / COARSE, W / COARSE), order=1).astype('float32')
    if up.shape != (H, W):
        tmp = np.full((H, W), float(np.nanmean(coarse)), 'float32')
        hh, ww = min(H, up.shape[0]), min(W, up.shape[1])
        tmp[:hh, :ww] = up[:hh, :ww]; up = tmp
    out = delta.copy(); out[void] = up[void]
    return out


def run_dsf(hma, T, C, H, W):
    if DSF_OUT.exists():
        print(f'  SKIP (exists): {DSF_OUT.name}'); return
    t0 = time.time()
    print(f'\n── DSF + ALOS ───────────────────────────────────────────────────')
    ref = fill_nan_nearest(load_aligned(ALOS_TIF, T, C, H, W, Resampling.bilinear))
    valid, void = np.isfinite(hma), ~np.isfinite(hma)
    delta = np.where(valid, hma - ref, np.nan).astype('float32')
    n_valid = int(valid.sum())
    print(f'  Valid pixels: {n_valid:,} ({n_valid/(H*W):.1%})  '
          f'Delta mean={np.nanmean(delta):.2f}m  std={np.nanstd(delta):.2f}m')
    delta_f = dsf_inpaint(delta, void)
    final = np.where(valid, hma, ref + delta_f).astype('float32')
    save_tif(final, T, C, H, W, DSF_OUT)
    print(f'  range={final.min():.0f}–{final.max():.0f}m  ({time.time()-t0:.0f}s)')


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Load ICESat-2 (from icesat2_468/ folder)
# ═══════════════════════════════════════════════════════════════════════════════
def load_icesat2(bbox):
    wmin, smin, emax, nmax = bbox
    recs = []
    h5_files = sorted(ICE_DIR.glob('ATL06*.h5'))
    if not h5_files:
        return pd.DataFrame()
    for fi, f in enumerate(h5_files):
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
                        recs.append(pd.DataFrame({'lat':lat[ok],'lon':lon[ok],
                                                  'h_li':el[ok],'file':fi}))
                except Exception: pass
    if not recs: return pd.DataFrame()
    return pd.concat(recs, ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Load Sentinel-2 bands
# ═══════════════════════════════════════════════════════════════════════════════
def load_s2_band(band_file, T, C, H, W):
    if not band_file.exists(): return None
    with rasterio.open(str(band_file)) as src:
        file_nodata = src.nodata
    arr = load_aligned(band_file, T, C, H, W, Resampling.bilinear, nodata=file_nodata)
    vmax = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 0.0
    if vmax > 5.0: arr = arr / 10000.0
    arr[(arr <= 1e-6) | (arr > 2.0)] = np.nan
    n_valid = int(np.isfinite(arr).sum())
    pct = n_valid / (H * W)
    if n_valid < H * W * 0.05:
        print(f'    {band_file.name}: {pct:.2%} coverage — too sparse, skipping')
        return None
    print(f'    {band_file.name}: valid={pct:.1%}  range={np.nanmin(arr):.3f}–{np.nanmax(arr):.3f}')
    return fill_nan_nearest(arr)


def load_s2_bands(T, C, H, W, use_swir=True):
    band_map = {'B03':'S2_B03.tif','B04':'S2_B04.tif','B08':'S2_B08.tif'}
    if use_swir: band_map.update({'B11':'S2_B11.tif','B12':'S2_B12.tif'})
    bands = {}
    for bname, fname in band_map.items():
        arr = load_s2_band(S2_DIR / fname, T, C, H, W)
        if arr is not None: bands[bname] = arr
    return bands


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Memory-efficient GBM (same as tile-503 pipeline)
# ═══════════════════════════════════════════════════════════════════════════════
TERRAIN_FEATS   = ['ref','slope','aspect_cos','aspect_sin','tpi_s','tpi_l','tri','curv']
S2_FEATS_NOSWIR = ['b3','b4','b8','ndvi','ndwi','s2grad']
S2_FEATS_SWIR   = ['b11','b12','ndsi','ndsi_swir']
GEO_FEATS       = ['lon','lat']


def compute_terrain_feature(name, ref_strip):
    eps = 8.0
    if name == 'ref':   return ref_strip.astype('float32')
    elif name == 'slope':
        sx = sobel(ref_strip, axis=1, mode='nearest') / (eps*8)
        sy = sobel(ref_strip, axis=0, mode='nearest') / (eps*8)
        return np.degrees(np.arctan(np.hypot(sx, sy))).astype('float32')
    elif name in ('aspect_cos','aspect_sin'):
        sx = sobel(ref_strip, axis=1, mode='nearest')
        sy = sobel(ref_strip, axis=0, mode='nearest')
        a = np.arctan2(sy, -sx)
        return (np.cos(a) if name=='aspect_cos' else np.sin(a)).astype('float32')
    elif name == 'tpi_s': return (ref_strip - uniform_filter(ref_strip, 11, mode='nearest')).astype('float32')
    elif name == 'tpi_l': return (ref_strip - uniform_filter(ref_strip, 51, mode='nearest')).astype('float32')
    elif name == 'tri':   return np.abs(ref_strip - uniform_filter(ref_strip, 5, mode='nearest')).astype('float32')
    elif name == 'curv':
        dzdx = np.gradient(ref_strip, eps, axis=1)
        dzdy = np.gradient(ref_strip, eps, axis=0)
        return (np.gradient(dzdx, eps, axis=1) + np.gradient(dzdy, eps, axis=0)).astype('float32')
    raise ValueError(f'Unknown feature: {name}')


def compute_s2_feature(name, s2):
    eps = 1e-6
    B3=s2.get('B03'); B4=s2.get('B04'); B8=s2.get('B08')
    B11=s2.get('B11'); B12=s2.get('B12')
    if name=='b3':  return B3
    if name=='b4':  return B4
    if name=='b8':  return B8
    if name=='b11': return B11
    if name=='b12': return B12
    if name=='ndvi' and B8 is not None and B4 is not None:
        return ((B8-B4)/(B8+B4+eps)).astype('float32')
    if name=='ndwi' and B3 is not None and B8 is not None:
        return ((B3-B8)/(B3+B8+eps)).astype('float32')
    if name=='s2grad' and B8 is not None:
        return np.hypot(sobel(B8,axis=1,mode='nearest'),
                        sobel(B8,axis=0,mode='nearest')).astype('float32')
    if name=='ndsi' and B3 is not None and B11 is not None:
        return ((B3-B11)/(B3+B11+eps)).astype('float32')
    if name=='ndsi_swir' and B11 is not None and B12 is not None:
        return ((B11-B12)/(B11+B12+eps)).astype('float32')
    return None


def build_feature_names(s2, use_swir):
    names = list(TERRAIN_FEATS)
    if 'B03' in s2 and 'B04' in s2 and 'B08' in s2:
        names += S2_FEATS_NOSWIR
        if use_swir and 'B11' in s2 and 'B12' in s2:
            names += S2_FEATS_SWIR
    names += GEO_FEATS
    return names


def run_gbm(hma, s2_bands_full, T, C, H, W, out_path, use_swir, bbox, icesat2_pts):
    if out_path.exists():
        print(f'  SKIP (exists): {out_path.name}'); return
    t0 = time.time()
    label = 'GBM-20(SWIR)+ALOS' if use_swir else 'GBM-15(terrain)+ALOS'
    print(f'\n── {label} ─────────────────────────────────')

    ref = fill_nan_nearest(load_aligned(ALOS_TIF, T, C, H, W, Resampling.bilinear))
    print(f'  Reference ALOS: {ref.min():.0f}–{ref.max():.0f}m')

    s2 = dict(s2_bands_full)
    if not use_swir: s2.pop('B11',None); s2.pop('B12',None)
    feat_names = build_feature_names(s2, use_swir)
    print(f'  Features ({len(feat_names)}): {feat_names}')

    # ICESat-2 → row/col
    lons, lats = icesat2_pts['lon'].tolist(), icesat2_pts['lat'].tolist()
    xs, ys = rio_transform('EPSG:4326', C, lons, lats)
    rr_all, cc_all = (np.asarray(v) for v in rio_rowcol(T, np.array(xs), np.array(ys)))
    inb_all = (rr_all >= 0) & (rr_all < H) & (cc_all >= 0) & (cc_all < W)
    is_void_pt = np.zeros(len(icesat2_pts), bool)
    is_void_pt[inb_all] = ~np.isfinite(hma[rr_all[inb_all], cc_all[inb_all]])
    train_mask = is_void_pt & inb_all
    print(f'  ICESat-2 in tile: {inb_all.sum():,}  in-void: {train_mask.sum():,}')
    if train_mask.sum() < 100:
        print('  ERROR: too few void training pts (<100) — skipping GBM'); return

    # Build training matrix one feature at a time
    print(f'  Building training matrix...')
    tr_rr = rr_all[train_mask]; tr_cc = cc_all[train_mask]
    hli = icesat2_pts['h_li'].values[train_mask].astype('float32')
    y_train_full = hli - ref[tr_rr, tr_cc]

    wmin, smin, emax, nmax = bbox
    lon_grid = (np.linspace(wmin, emax, W, dtype='float32')[np.newaxis,:]
                * np.ones(H, dtype='float32')[:,np.newaxis])
    lat_grid = (np.linspace(nmax, smin, H, dtype='float32')[:,np.newaxis]
                * np.ones(W, dtype='float32')[np.newaxis,:])

    X_cols = []
    for fn in feat_names:
        if fn in TERRAIN_FEATS:
            f2d = compute_terrain_feature(fn, ref)
            X_cols.append(f2d[tr_rr, tr_cc]); del f2d; gc.collect()
        elif fn == 'lon': X_cols.append(lon_grid[tr_rr, tr_cc])
        elif fn == 'lat': X_cols.append(lat_grid[tr_rr, tr_cc])
        else:
            f2d = compute_s2_feature(fn, s2)
            X_cols.append(f2d[tr_rr, tr_cc] if f2d is not None
                          else np.zeros(len(tr_rr), 'float32'))
        print(f'\r    feat {feat_names.index(fn)+1}/{len(feat_names)}: {fn}', end='', flush=True)
    print()

    X_train = np.stack(X_cols, axis=1); del X_cols; gc.collect()
    ok = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train_full)
    X_train = X_train[ok]; y_train_f = y_train_full[ok]
    files_tr = icesat2_pts['file'].values[train_mask][ok]

    all_files = np.unique(files_tr)
    np.random.seed(42)
    val_f = set(all_files[np.random.permutation(len(all_files))[:max(1,len(all_files)//3)]])
    vm = np.array([f in val_f for f in files_tr])
    X_tr, y_tr = X_train[~vm], y_train_f[~vm]
    X_va, y_va = X_train[vm],  y_train_f[vm]
    print(f'  Train: {len(X_tr):,}  Val: {len(X_va):,}')

    model = HistGradientBoostingRegressor(
        max_iter=500, max_depth=7, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=0.1, random_state=42)
    model.fit(X_tr, y_tr)
    if len(X_va) > 0:
        val_mae = float(np.mean(np.abs(model.predict(X_va) - y_va)))
        print(f'  Val residual MAE: {val_mae:.2f}m')
    del X_tr, y_tr, X_va, y_va, X_train, y_train_f; gc.collect()

    # Strip-by-strip inference
    print(f'  Inference: strip-by-strip {H}×{W}...')
    STRIP=200; BUFFER=30
    final = hma.copy(); void_hma = ~np.isfinite(hma)
    n_strips = (H + STRIP - 1) // STRIP

    for si, start_r in enumerate(range(0, H, STRIP)):
        end_r = min(H, start_r+STRIP)
        r0 = max(0, start_r-BUFFER); r1 = min(H, end_r+BUFFER)
        offset = start_r - r0
        void_strip = void_hma[start_r:end_r, :]
        if not void_strip.any(): continue
        void_rows_local, void_cols = np.where(void_strip)
        n_vp = len(void_rows_local)
        ref_buf = ref[r0:r1, :]
        Xb_cols = []
        for fn in feat_names:
            if fn in TERRAIN_FEATS:
                f2d = compute_terrain_feature(fn, ref_buf)
                Xb_cols.append(f2d[void_rows_local+offset, void_cols]); del f2d
            elif fn == 'lon': Xb_cols.append(lon_grid[start_r+void_rows_local, void_cols])
            elif fn == 'lat': Xb_cols.append(lat_grid[start_r+void_rows_local, void_cols])
            else:
                f2d = compute_s2_feature(fn, s2)
                Xb_cols.append(f2d[start_r+void_rows_local, void_cols]
                               if f2d is not None else np.zeros(n_vp,'float32'))
        Xb = np.stack(Xb_cols, axis=1); del Xb_cols; gc.collect()
        corrections = model.predict(Xb).astype('float32')
        final[start_r+void_rows_local, void_cols] = np.clip(
            ref[start_r+void_rows_local, void_cols] + corrections, 0, 9000)
        if (si+1) % 10 == 0 or si == n_strips-1:
            print(f'\r    strips {si+1}/{n_strips}', end='', flush=True)

    print(f'\r    strips {n_strips}/{n_strips}  done              ')
    save_tif(final, T, C, H, W, out_path)
    print(f'  range={final.min():.0f}–{final.max():.0f}m  '
          f'remaining NaN={np.isnan(final).sum():,}  ({(time.time()-t0)/60:.1f} min)')
    del final, ref; gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_total = time.time()
    print('=' * 70)
    print('IIT Jammu Region (tile-468) — Void Fill: DSF + GBM with ALOS')
    print('=' * 70)

    # ── Load HMA ──────────────────────────────────────────────────────────────
    hma, T, C, H, W, bbox = load_hma()

    # ── Download ALOS ─────────────────────────────────────────────────────────
    print('\n── STEP 0-A: ALOS AW3D30 ──────────────────────────────────────────')
    download_alos(bbox)
    align_alos(T, C, H, W)

    # ── Download Sentinel-2 ───────────────────────────────────────────────────
    print('\n── STEP 0-B: Sentinel-2 (Planetary Computer) ───────────────────────')
    download_sentinel2(bbox)

    # ── Download ICESat-2 ─────────────────────────────────────────────────────
    print('\n── STEP 0-C: ICESat-2 ATL06 (NASA Earthdata) ───────────────────────')
    has_ice = download_icesat2(bbox)

    # ── DSF (always runs) ─────────────────────────────────────────────────────
    print('\n── STEP 1: Delta Surface Fill ──────────────────────────────────────')
    run_dsf(hma, T, C, H, W)

    # ── GBM (only if ICESat-2 available) ──────────────────────────────────────
    if not has_ice:
        print('\n── STEP 2/3: GBM SKIPPED — no ICESat-2 data ───────────────────────')
        print('  Set EARTHDATA_USERNAME + EARTHDATA_PASSWORD env vars and re-run.')
    else:
        icesat2 = load_icesat2(bbox)
        print(f'\n── STEP 2: Load ICESat-2 ───────────────────────────────────────────')
        print(f'  Points in tile-468: {len(icesat2):,}')
        if len(icesat2) < 100:
            print('  Too few ICESat-2 points — GBM skipped.')
        else:
            print('\n── STEP 3: Sentinel-2 ──────────────────────────────────────────────')
            s2_all = load_s2_bands(T, C, H, W, use_swir=True)
            has_swir = 'B11' in s2_all and 'B12' in s2_all
            print(f'  S2 bands: {sorted(s2_all.keys())}  SWIR={has_swir}')

            print('\n── STEP 4: GBM void fill ───────────────────────────────────────────')
            run_gbm(hma, s2_all, T, C, H, W, GBM15_OUT,
                    use_swir=False, bbox=bbox, icesat2_pts=icesat2)
            run_gbm(hma, s2_all, T, C, H, W, GBM20_OUT,
                    use_swir=True,  bbox=bbox, icesat2_pts=icesat2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print('\n' + '=' * 70)
    print('OUTPUTS:')
    for label, p in [('DSF + ALOS',    DSF_OUT),
                     ('GBM-15 + ALOS', GBM15_OUT),
                     ('GBM-20 + ALOS', GBM20_OUT)]:
        status = f'{p.stat().st_size/1e6:.0f} MB' if p.exists() else 'NOT CREATED'
        print(f'  {label:<20}  {p.name:<35}  {status}')
    print(f'\nTotal: {(time.time()-t_total)/60:.1f} min')
    print('=' * 70)
