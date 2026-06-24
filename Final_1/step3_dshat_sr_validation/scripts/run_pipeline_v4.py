"""
run_pipeline_v4.py — DS-HAT CORRECT inference (all 3 bugs fixed)
================================================================
Fixes vs v2/v3:
  BUG 1 FIXED: Architecture — true WindowAttention (window_size=4, heads=4)
               not global attention on 4096 tokens
  BUG 2 FIXED: Support channels — 10 terrain+spectral features matching training:
               slope, aspect_cos, aspect_sin, plan_curv, prof_curv, TPI, TRI,
               NDVI, NDSI, nir_tsi_gradient — derived from HMA filled DEM + S2
  BUG 3 FIXED: Normalization — normalize_2_98 (p2/p98 clip) same as training

Training was done on AREA (Manali) region — NOT Nepal. Model knows this region.

Run:
    cd /Users/haranvs/Downloads/IITJ
    source venv/bin/activate
    python /Users/haranvs/Downloads/Claude_IITJ/scripts/run_pipeline_v4.py 2>&1 | tee /Users/haranvs/Downloads/Claude_IITJ/logs/pipeline_v4.log
"""
import sys, json, gc, warnings, time
from pathlib import Path
warnings.filterwarnings('ignore')

_TORCH = '/Users/haranvs/Downloads/Projects/IITT/drone_extraction_project/venv/lib/python3.14/site-packages'
if _TORCH not in sys.path:
    sys.path.insert(0, _TORCH)

import numpy as np
from scipy.ndimage import sobel, uniform_filter
import rasterio
from rasterio.warp import reproject as rio_reproject, transform_bounds
from rasterio.enums import Resampling
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Paths ──────────────────────────────────────────────────────────────────
IITJ   = Path('/Users/haranvs/Downloads/IITJ')
AREA   = IITJ / 'area'
SR_DIR = IITJ / 'sr_pipeline'
ICE    = IITJ / 'icesat2'
OUT    = Path('/Users/haranvs/Downloads/Claude_IITJ')

MODEL_PATH  = IITJ   / 'ds_hat_model_epoch150.pt'
COP_PATH    = AREA   / 'Copernicus_GLO30.tif'
HMA_PATH    = SR_DIR / 'HMA_8m_FeatureFused_BiasCorrected.tif'  # source for terrain derivs
TRUTH_PATH  = SR_DIR / 'HMA_8m_FeatureFused_BiasCorrected.tif'
ORIG_PATH   = AREA   / 'Clipped_HMA.tif'
S2 = {
    'B3': AREA / 'S2_B3_Green.tif',
    'B4': AREA / 'S2_B4_Red.tif',
    'B8': AREA / 'S2_B8_NIR.tif',
}

SR_OUT   = OUT / 'outputs'    / 'SR_v4_Output_AREA_8m.tif'
VAL_JSON = OUT / 'validation' / 'validation_report_v4.json'
VAL_PLOT = OUT / 'validation' / 'validation_plots_v4.png'
VAL_CSV  = OUT / 'validation' / 'comparison_table_v4.csv'

PATCH   = 64
OVERLAP = 32
PRIOR = {
    'Copernicus bilinear': {'mae': 25.48, 'rmse': 33.14},
    'Feature-Fused fill':  {'mae': 72.11, 'rmse': 132.36, 'bias': 0.001, 'r2': 0.9674},
    'Himalayan SRGAN':     {'mae': 77.74, 'rmse': 158.30},
    'DS-HAT v2 (zeros)':   {'mae': 73.27, 'rmse': 96.46},
}

# ══════════════════════════════════════════════════════════════════════════
# EXACT MODEL ARCHITECTURE (copied verbatim from Step3_DS_HAT_SR_Training.ipynb)
# ══════════════════════════════════════════════════════════════════════════
class WindowAttention(nn.Module):
    """True window-based self-attention: window_size=4, heads=4."""
    def __init__(self, dim=64, window_size=4, heads=4, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        hp, wp = xp.shape[-2:]
        windows = xp.unfold(2, ws, ws).unfold(3, ws, ws)
        windows = windows.permute(0, 2, 3, 4, 5, 1).contiguous().view(-1, ws*ws, c)
        windows = self.norm(windows)
        out, _ = self.attn(windows, windows, windows, need_weights=False)
        out = out.view(b, hp//ws, wp//ws, ws, ws, c).permute(0,5,1,3,2,4).contiguous()
        out = out.view(b, c, hp, wp)
        return out[:, :, :h, :w]


class ChannelAttention(nn.Module):
    def __init__(self, dim=64, reduction=4):
        super().__init__()
        hidden = max(dim // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, dim, 1), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.net(x)


class RHAB(nn.Module):
    """Residual Hybrid Attention Block."""
    def __init__(self, dim=64, window_size=4, heads=4, dropout=0.1):
        super().__init__()
        self.win_attn = WindowAttention(dim, window_size, heads, dropout)
        self.norm2    = nn.LayerNorm(dim)
        self.channel  = ChannelAttention(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim*2, 1), nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(dim*2, dim, 1),
        )
    def forward(self, x):
        x = x + self.win_attn(x)
        b, c, h, w = x.shape
        y = self.norm2(x.permute(0,2,3,1).contiguous()).permute(0,3,1,2).contiguous()
        x = x + self.channel(y)
        x = x + self.ffn(x)
        return x


class WindowCrossAttention(nn.Module):
    """Window-based cross-attention: DEM queries support."""
    def __init__(self, dim=64, window_size=4, heads=4, dropout=0.1):
        super().__init__()
        self.window_size = window_size
        self.q_norm  = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn    = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.proj    = nn.Conv2d(dim, dim, 1)

    def _windows(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        xp = F.pad(x, (0, (ws-w%ws)%ws, 0, (ws-h%ws)%ws), mode='reflect')
        hp, wp = xp.shape[-2:]
        wins = xp.unfold(2, ws, ws).unfold(3, ws, ws)
        wins = wins.permute(0,2,3,4,5,1).contiguous().view(-1, ws*ws, c)
        return wins, hp, wp

    def forward(self, dem_feat, support_feat):
        b, c, h, w = dem_feat.shape
        ws = self.window_size
        q,  hp, wp = self._windows(dem_feat)
        kv, _,  _  = self._windows(support_feat)
        out, _ = self.attn(self.q_norm(q), self.kv_norm(kv), self.kv_norm(kv),
                            need_weights=False)
        out = out.view(b, hp//ws, wp//ws, ws, ws, c).permute(0,5,1,3,2,4).contiguous()
        out = out.view(b, c, hp, wp)[:, :, :h, :w]
        return dem_feat + self.proj(out)


class DS_HAT_DEM(nn.Module):
    """Dual-Stream Hybrid Attention Transformer — exact training architecture."""
    def __init__(self, support_channels=10, dim=64, heads=4, window_size=4, dropout=0.1):
        super().__init__()
        self.dem_head = nn.Sequential(
            nn.Conv2d(1, dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.dem_blocks = nn.Sequential(
            *[RHAB(dim, window_size, heads, dropout) for _ in range(4)])
        self.support_head = nn.Sequential(
            nn.Conv2d(support_channels, dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
        )
        self.cross_blocks = nn.ModuleList(
            [WindowCrossAttention(dim, window_size, heads, dropout) for _ in range(2)])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim*2, dim, 1), nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(dim, 1, 3, padding=1),
        )

    def forward(self, dem, support):
        dem_feat     = self.dem_blocks(self.dem_head(dem))
        support_feat = self.support_head(support)
        cross = dem_feat
        for block in self.cross_blocks:
            cross = block(cross, support_feat)
        residual = self.fuse(torch.cat([cross, support_feat], dim=1))
        return dem + residual   # ← predict residual correction, not absolute

# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════
def normalize_2_98(arr):
    """Exact normalization used in training: 2nd–98th percentile clip → [0,1]."""
    arr = np.asarray(arr, dtype='float32')
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return np.zeros_like(arr)
    arr = np.nan_to_num(arr, nan=float(np.nanmedian(arr)),
                         posinf=float(np.nanmedian(arr)),
                         neginf=float(np.nanmedian(arr)))
    lo, hi = np.percentile(arr[np.isfinite(arr)], [2, 98])
    if hi <= lo:
        return np.zeros_like(arr, dtype='float32')
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype('float32')


def fill_nan_nearest(arr):
    """Replace NaN with nearest valid value."""
    from scipy.ndimage import distance_transform_edt
    arr = np.asarray(arr, dtype='float32')
    bad = ~np.isfinite(arr)
    if not bad.any():
        return arr
    _, inds = distance_transform_edt(bad, return_indices=True)
    return arr[tuple(inds)].astype('float32')


def load_aligned(src_path, dst_transform, dst_crs, dst_h, dst_w,
                 res=Resampling.bilinear, nodata_val=None):
    out = np.empty((dst_h, dst_w), dtype='float32')
    with rasterio.open(str(src_path)) as s:
        nd = nodata_val if nodata_val is not None else s.nodata
        rio_reproject(source=rasterio.band(s,1), destination=out,
                      src_transform=s.transform, src_crs=s.crs,
                      dst_transform=dst_transform, dst_crs=dst_crs,
                      resampling=res, src_nodata=nd, dst_nodata=np.nan)
    return out


def terrain_derivatives(dem_arr, pixel_size=8.0):
    """
    Compute same terrain features as training notebook Stage 4.
    Returns: slope_deg, aspect, plan_curv, prof_curv, TPI, TRI
    """
    z = fill_nan_nearest(dem_arr)
    dx = sobel(z, axis=1, mode='nearest') / (8.0 * pixel_size)
    dy = sobel(z, axis=0, mode='nearest') / (8.0 * pixel_size)
    slope_rad = np.arctan(np.hypot(dx, dy))
    slope_deg = np.degrees(slope_rad).astype('float32')
    aspect    = np.arctan2(dy, -dx).astype('float32')

    dzdx  = np.gradient(z, pixel_size, axis=1)
    dzdy  = np.gradient(z, pixel_size, axis=0)
    d2x   = np.gradient(dzdx, pixel_size, axis=1)
    d2y   = np.gradient(dzdy, pixel_size, axis=0)
    d2xy  = np.gradient(dzdx, pixel_size, axis=0)
    p, q, r, s_c, t = dzdx, dzdy, d2x, d2xy, d2y
    eps   = 1e-6
    grad2 = p*p + q*q
    plan_curv = ((q*q*r - 2*p*q*s_c + p*p*t) /
                 ((grad2 + eps)**1.5)).astype('float32')
    prof_curv = ((p*p*r + 2*p*q*s_c + q*q*t) /
                 ((grad2 + eps) * (1 + grad2)**1.5 + eps)).astype('float32')

    tpi = (z - uniform_filter(z, size=25, mode='nearest')).astype('float32')

    padded  = np.pad(z, 1, mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3,3))
    tri = np.sqrt(np.nanmean((windows - z[..., None, None])**2,
                              axis=(-2,-1))).astype('float32')
    return slope_deg, aspect, plan_curv, prof_curv, tpi, tri


def build_support(hma_arr, s2_b3, s2_b4, s2_b8):
    """
    Build 10-channel support array exactly matching training Stage 4.
    Channels: slope, aspect_cos, aspect_sin, plan_curv, prof_curv,
              TPI, TRI, NDVI, NDSI, nir_tsi_gradient
    """
    print('  Computing terrain derivatives from HMA filled DEM...')
    slope, aspect, plan_c, prof_c, tpi, tri = terrain_derivatives(hma_arr)
    gc.collect()

    print('  Computing spectral indices from Sentinel-2...')
    eps  = 1e-6
    ndvi = ((s2_b8 - s2_b4) / (s2_b8 + s2_b4 + eps)).astype('float32')
    ndsi = ((s2_b3 - s2_b8) / (s2_b3 + s2_b8 + eps)).astype('float32')

    nir_grad = np.hypot(
        sobel(fill_nan_nearest(s2_b8), axis=1, mode='nearest'),
        sobel(fill_nan_nearest(s2_b8), axis=0, mode='nearest')).astype('float32')
    tsi_grad = np.hypot(
        sobel(fill_nan_nearest(s2_b4), axis=1, mode='nearest'),
        sobel(fill_nan_nearest(s2_b4), axis=0, mode='nearest')).astype('float32')
    nir_tsi = np.maximum(
        normalize_2_98(nir_grad), normalize_2_98(tsi_grad)).astype('float32')

    support = np.stack([
        normalize_2_98(slope),
        normalize_2_98(np.cos(aspect)),
        normalize_2_98(np.sin(aspect)),
        normalize_2_98(plan_c),
        normalize_2_98(prof_c),
        normalize_2_98(tpi),
        normalize_2_98(tri),
        normalize_2_98(ndvi),
        normalize_2_98(ndsi),
        nir_tsi,
    ], axis=0).astype('float32')

    print(f'  Support shape: {support.shape}  '
          f'range [{support.min():.3f}, {support.max():.3f}]')
    return support


def metrics(pred, truth, label='', void_mask=None):
    mask = np.isfinite(pred) & np.isfinite(truth)
    if mask.sum() < 10:
        print(f'  {label}: only {mask.sum()} valid — skip'); return None
    p, t = pred[mask].astype('float64'), truth[mask].astype('float64')
    err  = p - t
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(np.mean(err))
    ss   = float(np.sum((t-t.mean())**2))
    r2   = float(1 - np.sum(err**2)/ss) if ss > 0 else float('nan')
    p95  = float(np.percentile(np.abs(err), 95))
    res  = {'n': int(mask.sum()), 'mae': mae, 'rmse': rmse,
            'bias': bias, 'r2': r2, 'p95': p95}
    print(f'\n  {label} (n={mask.sum():,}):')
    print(f'    MAE={mae:.3f}m  RMSE={rmse:.3f}m  Bias={bias:.3f}m  '
          f'R2={r2:.4f}  P95={p95:.2f}m')
    if void_mask is not None:
        for vl, vm in [('valid_pixels',~void_mask),('void_pixels',void_mask)]:
            cm = mask & vm
            if cm.sum() > 10:
                e2 = pred[cm] - truth[cm]
                res[vl] = {'n': int(cm.sum()),
                           'mae':  float(np.mean(np.abs(e2))),
                           'rmse': float(np.sqrt(np.mean(e2**2)))}
                print(f'    {vl}: n={cm.sum():,}  '
                      f'MAE={res[vl]["mae"]:.3f}m  RMSE={res[vl]["rmse"]:.3f}m')
    return res


def sample_raster(path, lons, lats):
    from pyproj import Transformer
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
    print(f'    {Path(path).name}: {np.isfinite(vals).sum():,}/{len(lons):,} valid')
    return vals

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — INFERENCE
# ══════════════════════════════════════════════════════════════════════════
def run_inference():
    print('\n'+'='*65)
    print('STEP 1: DS-HAT v4 Inference (correct architecture + correct support)')
    print('='*65)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  Device: {device}')

    model = DS_HAT_DEM().to(device)
    ckpt  = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
    miss, unex = model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Params: {n_params:,}  Epoch: {ckpt["epoch"]}  Val-loss: {ckpt["val_loss"]:.6f}')
    if miss:  print(f'  WARN missing: {miss}')
    if unex:  print(f'  WARN unexpected: {unex}')
    if miss or unex:
        raise RuntimeError('Weight mismatch — check architecture definition.')

    # Reference grid from HMA filled DEM
    with rasterio.open(str(HMA_PATH)) as ref:
        dst_crs = ref.crs; dst_transform = ref.transform
        dst_h   = ref.height; dst_w = ref.width
        profile = ref.profile.copy()
    print(f'  Grid: {dst_h} × {dst_w}  CRS: Albers HMA')

    # Copernicus (DEM input)
    print('  Loading Copernicus 30m → 8m grid...')
    cop = np.empty((dst_h, dst_w), dtype='float32')
    with rasterio.open(str(COP_PATH)) as src:
        rio_reproject(source=rasterio.band(src,1), destination=cop,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=dst_transform, dst_crs=dst_crs,
                      resampling=Resampling.bilinear,
                      src_nodata=src.nodata, dst_nodata=np.nan)
    print(f'  Cop range: {np.nanmin(cop):.1f}–{np.nanmax(cop):.1f} m')

    # HMA filled DEM (for terrain derivatives)
    print('  Loading HMA filled DEM for terrain derivatives...')
    with rasterio.open(str(HMA_PATH)) as src:
        hma = src.read(1).astype('float32')
        nd  = src.nodata
        if nd is not None: hma[hma==nd] = np.nan

    # Sentinel-2 bands
    print('  Loading Sentinel-2 bands...')
    s2 = {}
    for name, path in S2.items():
        arr = load_aligned(path, dst_transform, dst_crs, dst_h, dst_w,
                           res=Resampling.cubic, nodata_val=0)
        arr[arr == 0] = np.nan
        s2[name] = arr
        print(f'    S2-{name}: valid={np.isfinite(arr).mean():.1%}')
        gc.collect()

    # Build 10-channel support
    support_full = build_support(hma, s2['B3'], s2['B4'], s2['B8'])
    del hma, s2; gc.collect()

    # Sliding window inference
    sr_out  = np.zeros((dst_h, dst_w), dtype='float32')
    cnt_map = np.zeros((dst_h, dst_w), dtype='float32')
    step    = PATCH - OVERLAP
    rows_i  = list(range(0, max(dst_h-PATCH+1, 1), step))
    cols_i  = list(range(0, max(dst_w-PATCH+1, 1), step))
    # Ensure last patch covers edge
    if rows_i[-1] != max(dst_h-PATCH, 0): rows_i.append(max(dst_h-PATCH, 0))
    if cols_i[-1] != max(dst_w-PATCH, 0): cols_i.append(max(dst_w-PATCH, 0))
    total = len(rows_i) * len(cols_i)
    print(f'  Patches: {total:,}  (patch={PATCH}, stride={step})')
    t0 = time.time()
    done = 0

    with torch.no_grad():
        for r in rows_i:
            for c in cols_i:
                patch = cop[r:r+PATCH, c:c+PATCH]
                if np.isnan(patch).mean() > 0.5:
                    done += 1; continue

                p_mean = float(np.nanmean(patch))
                p_std  = max(float(np.nanstd(patch)), 1e-3)
                norm   = np.nan_to_num((patch-p_mean)/p_std, nan=0.0).astype('float32')

                inp = torch.tensor(norm[None,None], dtype=torch.float32, device=device)
                sup = torch.tensor(
                    support_full[:, r:r+PATCH, c:c+PATCH][None],
                    dtype=torch.float32, device=device)

                # Model outputs: normalized_cop + residual (in normalized space)
                pred   = model(inp, sup).squeeze().cpu().numpy()
                pred_d = (pred * p_std + p_mean).astype('float32')  # denormalize
                sr_out [r:r+PATCH, c:c+PATCH] += pred_d
                cnt_map[r:r+PATCH, c:c+PATCH] += 1.0
                done += 1
                if done % 5000 == 0:
                    el  = time.time()-t0
                    eta = el/done*(total-done)
                    print(f'  Progress: {done:,}/{total:,} ({done/total*100:.1f}%)'
                          f'  elapsed={el/60:.1f}m  ETA={eta/60:.1f}m')

    valid = cnt_map > 0
    sr_out[valid]  /= cnt_map[valid]
    sr_out[~valid]  = np.nan
    del cop, support_full, cnt_map; gc.collect()

    print(f'\n  Done in {(time.time()-t0)/60:.1f} min')
    print(f'  SR range  : {np.nanmin(sr_out):.1f}–{np.nanmax(sr_out):.1f} m')
    print(f'  NaN frac  : {np.isnan(sr_out).mean():.3%}')

    profile.update(dtype='float32', count=1, nodata=np.nan,
                   compress='deflate', predictor=3,
                   tiled=True, blockxsize=256, blockysize=256)
    for k in ['_FillValue','missing_value']: profile.pop(k, None)
    SR_OUT.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(str(SR_OUT), 'w', **profile) as dst:
        dst.write(sr_out, 1)
    print(f'  Saved: {SR_OUT}  ({SR_OUT.stat().st_size/1e6:.1f} MB)')
    return sr_out, profile


# ══════════════════════════════════════════════════════════════════════════
# STEP 2A — PIXEL VALIDATION
# ══════════════════════════════════════════════════════════════════════════
def level_a(sr_arr):
    print('\n'+'='*65)
    print('STEP 2A: Pixel Validation vs HMA FeatureFused Ground Truth')
    print('='*65)
    with rasterio.open(str(SR_OUT)) as src:
        T, C, H, W = src.transform, src.crs, src.height, src.width
    truth = load_aligned(TRUTH_PATH, T, C, H, W)
    cop   = load_aligned(COP_PATH,   T, C, H, W)
    orig  = load_aligned(ORIG_PATH,  T, C, H, W)
    void_mask = ~(np.isfinite(orig) & (orig>-1000) & (orig<9000))
    del orig; gc.collect()
    print(f'  Void: {void_mask.mean():.2%}   Valid: {(~void_mask).mean():.2%}')
    sr_m  = metrics(sr_arr, truth, 'DS-HAT v4 SR (pixel)', void_mask)
    cop_m = metrics(cop,    truth, 'Copernicus bilinear (pixel)', void_mask)
    del truth; gc.collect()
    return cop, sr_m, cop_m, void_mask


# ══════════════════════════════════════════════════════════════════════════
# STEP 2B — ICESAT-2 VALIDATION
# ══════════════════════════════════════════════════════════════════════════
def level_b():
    print('\n'+'='*65)
    print('STEP 2B: ICESat-2 ATL06 Validation')
    print('='*65)
    try:
        import h5py, pandas as pd
    except ImportError as e:
        print(f'  SKIP: {e}'); return None, None, None

    with rasterio.open(str(SR_OUT)) as src:
        bnds = transform_bounds(src.crs,'EPSG:4326',
                                 src.bounds.left,src.bounds.bottom,
                                 src.bounds.right,src.bounds.top)
    w_min, s_min, e_max, n_max = bnds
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
                    ok   = ((lat>=s_min)&(lat<=n_max)&(lon>=w_min)&(lon<=e_max)&
                            (qual==0)&np.isfinite(elev)&(elev>0)&(elev<9000))
                    if ok.sum()>0:
                        import pandas as pd
                        records.append(pd.DataFrame(
                            {'lat':lat[ok],'lon':lon[ok],'h_li':elev[ok]}))
                except: pass

    if not records:
        print('  No points.'); return None, None, None
    import pandas as pd
    pts = pd.concat(records, ignore_index=True)
    print(f'  Quality-0 points: {len(pts):,}')

    # Geoid correction
    from scipy.interpolate import LinearNDInterpolator
    known = np.array([[32.0,77.0,-41.5],[32.0,77.5,-41.8],
                       [32.5,77.0,-42.0],[32.5,77.5,-42.3]])
    N = LinearNDInterpolator(known[:,:2], known[:,2])(
        np.column_stack([pts['lat'].values, pts['lon'].values]))
    N = np.where(np.isfinite(N), N, -41.9)
    pts['h_ref'] = pts['h_li'].values - N

    print('  Sampling rasters...')
    pts['sr_val']   = sample_raster(SR_OUT,    pts['lon'].values, pts['lat'].values)
    pts['cop_val']  = sample_raster(COP_PATH,  pts['lon'].values, pts['lat'].values)
    pts['orig_val'] = sample_raster(ORIG_PATH, pts['lon'].values, pts['lat'].values)
    pts['is_void']  = ~(np.isfinite(pts['orig_val'].values) &
                        (pts['orig_val'].values>-1000) &
                        (pts['orig_val'].values<9000))

    h_ref = pts['h_ref'].values
    ice_sr  = metrics(pts['sr_val'].values,  h_ref, 'DS-HAT v4 vs ICESat-2')
    ice_cop = metrics(pts['cop_val'].values, h_ref, 'Copernicus vs ICESat-2')

    # Auto-fallback to raw h_li if geoid bias is too large
    if ice_sr and abs(ice_sr['bias']) > 100:
        h_raw = pts['h_li'].values
        ice_sr_r  = metrics(pts['sr_val'].values,  h_raw, 'DS-HAT v4 vs ICESat-2 (raw)')
        ice_cop_r = metrics(pts['cop_val'].values, h_raw, 'Copernicus vs ICESat-2 (raw)')
        if ice_sr_r and abs(ice_sr_r['bias']) < abs(ice_sr['bias']):
            print('  Using raw h_li (smaller bias)')
            pts['h_ref'] = h_raw
            ice_sr, ice_cop = ice_sr_r, ice_cop_r

    return pts, ice_sr, ice_cop

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — FIGURE + STEP 4 — SAVE + MAIN
# ══════════════════════════════════════════════════════════════════════════
def make_figure(sr, cop, void_mask, pts, ice_sr, ice_cop, sr_m, cop_m):
    print('\n'+'='*65); print('STEP 3: 4-panel figure'); print('='*65)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(20,16))
    gs  = gridspec.GridSpec(2,2,figure=fig,hspace=0.35,wspace=0.3)

    # Panel 1 — Scatter
    ax1 = fig.add_subplot(gs[0,0])
    if pts is not None and ice_sr and np.isfinite(pts['sr_val'].values).sum()>10:
        ok = np.isfinite(pts['sr_val'].values)&np.isfinite(pts['h_ref'].values)
        x,y = pts['h_ref'].values[ok], pts['sr_val'].values[ok]
        isv = pts['is_void'].values[ok]
        ax1.scatter(x[~isv],y[~isv],s=4,alpha=0.4,c='steelblue',
                     label='Non-void',rasterized=True)
        ax1.scatter(x[isv], y[isv], s=4,alpha=0.4,c='coral',
                     label='Void',rasterized=True)
        lo,hi=min(x.min(),y.min()),max(x.max(),y.max())
        ax1.plot([lo,hi],[lo,hi],'k--',lw=1.5)
        ax1.set_title(f'Panel 1: DS-HAT v4 vs ICESat-2\n'
                       f'MAE={ice_sr["mae"]:.2f}m  R²={ice_sr["r2"]:.4f}  '
                       f'Bias={ice_sr["bias"]:.2f}m',fontsize=11)
        ax1.legend(markerscale=3,fontsize=9)
    else:
        ax1.text(0.5,0.5,'No valid SR\nICESat-2 samples',ha='center',
                  va='center',transform=ax1.transAxes,fontsize=12)
    ax1.set_xlabel('ICESat-2 (m)',fontsize=11); ax1.set_ylabel('DS-HAT v4 (m)',fontsize=11)

    # Panel 2 — Error histogram
    ax2 = fig.add_subplot(gs[0,1])
    if pts is not None and np.isfinite(pts['sr_val'].values).sum()>10:
        se=pts['sr_val'].values-pts['h_ref'].values
        ce=pts['cop_val'].values-pts['h_ref'].values
        ok_s=np.isfinite(se); ok_c=np.isfinite(ce)
        ax2.hist(se[ok_s],bins=80,alpha=0.65,range=(-200,200),density=True,
                  color='steelblue',label=f'DS-HAT v4 (n={ok_s.sum():,})')
        ax2.hist(ce[ok_c],bins=80,alpha=0.55,range=(-200,200),density=True,
                  color='orange',label=f'Copernicus (n={ok_c.sum():,})')
        ax2.legend(fontsize=9)
    ax2.axvline(0,color='k',lw=1.5,linestyle='--')
    ax2.set_xlabel('Error (m)',fontsize=11); ax2.set_ylabel('Density',fontsize=11)
    ax2.set_title('Panel 2: Error Distribution vs ICESat-2',fontsize=11)

    # Panel 3 — Spatial error map
    ax3 = fig.add_subplot(gs[1,0])
    if pts is not None and np.isfinite(pts['sr_val'].values).sum()>10:
        ok  = np.isfinite(pts['sr_val'].values)&np.isfinite(pts['h_ref'].values)
        ev  = pts['sr_val'].values[ok]-pts['h_ref'].values[ok]
        lns,lts = pts['lon'].values[ok],pts['lat'].values[ok]
        with rasterio.open(str(SR_OUT)) as src:
            step=max(1,src.height//400); bg=src.read(1)[::step,::step].astype('float32')
            ll=transform_bounds(src.crs,'EPSG:4326',
                                 src.bounds.left,src.bounds.bottom,
                                 src.bounds.right,src.bounds.top)
        ax3.imshow(np.clip(bg,np.nanpercentile(bg,2),np.nanpercentile(bg,98)),
                    cmap='terrain',extent=[ll[0],ll[2],ll[1],ll[3]],
                    aspect='auto',alpha=0.6,origin='upper')
        vmax=float(np.percentile(np.abs(ev),95)) if len(ev)>0 else 50.
        sc=ax3.scatter(lns,lts,c=ev,cmap='RdBu_r',vmin=-vmax,vmax=vmax,
                        s=6,alpha=0.8,rasterized=True)
        plt.colorbar(sc,ax=ax3,label='Error (m)',shrink=0.8)
    ax3.set_title('Panel 3: Spatial Error Map (DS-HAT v4)',fontsize=11)
    ax3.set_xlabel('Longitude',fontsize=10); ax3.set_ylabel('Latitude',fontsize=10)

    # Panel 4 — MAE bar chart (all versions)
    ax4 = fig.add_subplot(gs[1,1])
    dshat_mae = ice_sr['mae'] if ice_sr else float('nan')
    names  = ['Copernicus\nbilinear','Feature-Fused\nfill',
               'Himalayan\nSRGAN','DS-HAT v2\n(zeros)','DS-HAT v4\n(correct)']
    maes   = [25.48, 72.11, 77.74, 73.27, dshat_mae]
    colors = ['#4C72B0','#DD8452','#C44E52','#8172B2','#55A868']
    bars   = ax4.bar(names,maes,color=colors,edgecolor='black',linewidth=0.8)
    for bar,val in zip(bars,maes):
        if not np.isnan(val):
            ax4.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.3,
                      f'{val:.1f}m',ha='center',va='bottom',fontsize=9,fontweight='bold')
    ax4.axhline(25.48,color='navy',linestyle='--',lw=1.5,label='Baseline (25.48m)')
    ax4.set_ylabel('MAE (m)',fontsize=11)
    ax4.set_title('Panel 4: MAE Comparison — All Methods',fontsize=11)
    ax4.legend(fontsize=9)
    vm=[v for v in maes if not np.isnan(v)]
    if vm: ax4.set_ylim(0,max(vm)*1.2)

    fig.suptitle('DS-HAT v4 — Correct Architecture + Correct Support\n'
                  'Manali / Lahaul-Spiti, NW Indian Himalayas',
                  fontsize=14,fontweight='bold',y=1.01)
    VAL_PLOT.parent.mkdir(parents=True,exist_ok=True)
    plt.savefig(str(VAL_PLOT),dpi=150,bbox_inches='tight')
    plt.close()
    print(f'  Saved: {VAL_PLOT}')


def save_outputs(sr_m, cop_m, ice_sr, ice_cop):
    print('\n'+'='*65); print('STEP 4: Saving outputs'); print('='*65)
    import pandas as pd
    report = {'model':'ds_hat_model_epoch150.pt','epoch':150,'val_loss':0.059433,
               'architecture':'WindowAttention(window=4,heads=4)+ChannelAttention+CrossAttn',
               'support':'slope,aspect_cos,aspect_sin,plan_curv,prof_curv,TPI,TRI,NDVI,NDSI,NIR_TSI',
               'generated':time.strftime('%Y-%m-%d %H:%M:%S'),
               'pixel_validation':{'ds_hat_v4':sr_m,'copernicus':cop_m},
               'icesat2_validation':{'ds_hat_v4':ice_sr,'copernicus':ice_cop},
               'prior_baselines':PRIOR}
    VAL_JSON.parent.mkdir(parents=True,exist_ok=True)
    with open(str(VAL_JSON),'w') as f: json.dump(report,f,indent=2,default=str)
    print(f'  Saved: {VAL_JSON}')

    def fmt(v,prec=2):
        return f'{v:.{prec}f}m' if (v is not None and
                not(isinstance(v,float) and np.isnan(v))) else 'N/A'
    di = ice_sr or {}
    rows=[
        {'Method':'Copernicus bilinear',     'MAE':fmt(25.48),'RMSE':fmt(33.14),'Bias':'N/A','R2':'N/A'},
        {'Method':'Feature-Fused fill',      'MAE':fmt(72.11),'RMSE':fmt(132.36),'Bias':fmt(0.001),'R2':'0.9674'},
        {'Method':'Himalayan SRGAN',         'MAE':fmt(77.74),'RMSE':fmt(158.30),'Bias':'N/A','R2':'N/A'},
        {'Method':'DS-HAT v2 (zeros)',       'MAE':fmt(73.27),'RMSE':fmt(96.46),'Bias':fmt(-66.33),'R2':'0.9833'},
        {'Method':'DS-HAT v4 (correct)',     'MAE':fmt(di.get('mae')),'RMSE':fmt(di.get('rmse')),
         'Bias':fmt(di.get('bias')),'R2':f'{di["r2"]:.4f}' if di.get('r2') is not None else 'N/A'},
    ]
    df=pd.DataFrame(rows); df.to_csv(str(VAL_CSV),index=False)
    print(f'  Saved: {VAL_CSV}')

    print('\n'+'='*72)
    print(f'{"Method":<30} {"MAE":>8} {"RMSE":>9} {"Bias":>9} {"R2":>8}')
    print('-'*72)
    for _,row in df.iterrows():
        print(f'{row["Method"]:<30} {row["MAE"]:>8} {row["RMSE"]:>9} '
              f'{row["Bias"]:>9} {row["R2"]:>8}')
    print('='*72)

    dshat_mae = di.get('mae')
    if dshat_mae and dshat_mae < 25.48:
        print(f'\n✓ DS-HAT v4 BEATS Copernicus by {25.48-dshat_mae:.2f}m '
              f'({(25.48-dshat_mae)/25.48*100:.1f}% improvement!)')
    elif dshat_mae:
        print(f'\n✗ DS-HAT v4: {dshat_mae:.2f}m  (gap={dshat_mae-25.48:.2f}m from baseline)')
    print(f'\nAll outputs → {OUT}')


if __name__ == '__main__':
    print(f'Pipeline v4 started: {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print('='*65)
    for label,p in [('Model (epoch 150)',MODEL_PATH),('Copernicus DEM',COP_PATH),
                     ('HMA filled DEM',HMA_PATH),('S2 B3',S2['B3']),
                     ('S2 B4',S2['B4']),('S2 B8',S2['B8']),
                     ('HMA ground truth',TRUTH_PATH),('Original HMA',ORIG_PATH),
                     ('ICESat-2 dir',ICE)]:
        ok=p.exists()
        sz=(f'{p.stat().st_size/1e6:.1f}MB' if(ok and p.is_file()) else('DIR' if ok else 'MISSING'))
        print(f'  {"OK" if ok else "MISS":<5} {label:<22} {p.name}  {sz}')
        if not ok: print(f'\nERROR: {label} missing.'); exit(1)

    sr_raw, profile = run_inference()
    cop, sr_m, cop_m, void_mask = level_a(sr_raw)
    pts, ice_sr, ice_cop        = level_b()
    make_figure(sr_raw, cop, void_mask, pts, ice_sr, ice_cop, sr_m, cop_m)
    save_outputs(sr_m, cop_m, ice_sr, ice_cop)
    print(f'\nPipeline v4 complete: {time.strftime("%Y-%m-%d %H:%M:%S")}')
