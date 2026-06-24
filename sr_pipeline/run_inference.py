"""
run_inference.py
================
Converts Copernicus GLO-30 (30m) to 8m Super-Resolution DEM
using the trained DS-HAT model.

HOW TO RUN:
    cd /Users/haranvs/Downloads/IITJ
    source venv/bin/activate
    python sr_pipeline/run_inference.py

INPUTS NEEDED (set paths in CONFIG below):
    model_path   : best_model.pt          (trained weights)
    cop_path     : Copernicus_GLO30.tif   (30m input DEM)
    ref_path     : Clipped_HMA.tif        (reference grid — defines output resolution/extent)

OUTPUT:
    SR_Output_8m.tif  (8m super-resolved DEM, same extent as ref_path)
"""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject as rio_reproject
from rasterio.enums import Resampling
import torch
import torch.nn as nn
import gc

# ═══════════════════════════════════════════════════════════════
# CONFIG — paths auto-resolved from sr_pipeline/ folder
# ═══════════════════════════════════════════════════════════════
# Base directory = wherever this script lives
_HERE  = Path(__file__).parent                    # sr_pipeline/
_IITJ  = _HERE.parent                             # IITJ/
_AREA  = _IITJ / 'area'                           # IITJ/area/

CONFIG = {
    # model — look in sr_pipeline/ first, then Nepal/, then IITJ/
    'model_path' : next(
        (p for p in [
            _HERE  / 'best_model.pt',
            _IITJ  / 'Nepal' / 'best_model.pt',
            _IITJ  / 'best_model.pt',
        ] if p.exists()),
        _HERE / 'best_model.pt'   # fallback (will show MISSING)
    ),

    # Copernicus 30m input
    'cop_path'   : _AREA / 'Copernicus_GLO30.tif',

    # Reference grid — best filled DEM
    'ref_path'   : next(
        (p for p in [
            _HERE  / 'HMA_8m_FeatureFused_BiasCorrected.tif',
            _AREA  / 'fused_fill_outputs' / 'HMA_8m_FeatureFused_BiasCorrected.tif',
            _AREA  / 'HMA_8m_FeatureFused_BiasCorrected.tif',
        ] if p.exists()),
        _HERE / 'HMA_8m_FeatureFused_BiasCorrected.tif'  # fallback
    ),

    # Output SR DEM
    'out_path'   : _AREA / 'SR_Output_8m.tif',

    'patch_size' : 64,
    'stride'     : 32,
}
# ═══════════════════════════════════════════════════════════════


# ── Model definition (matches saved weights exactly) ─────────────────────────
class AttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=1):
        super().__init__()
        self.attn = nn.ModuleDict({
            'norm': nn.LayerNorm(dim),
            'attn': nn.MultiheadAttention(dim, num_heads, batch_first=True),
        })
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim*2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim*2, dim, 1),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        tokens      = x.view(B, C, -1).permute(0, 2, 1)
        normed      = self.attn['norm'](tokens)
        out, _      = self.attn['attn'](normed, normed, normed)
        tokens      = tokens + out
        x2          = tokens.permute(0, 2, 1).view(B, C, H, W)
        return x2 + self.ffn(x2)


class DS_HAT_DEM(nn.Module):
    def __init__(self, support_channels=10, feat_dim=64,
                 num_blocks=3, num_heads=1):
        super().__init__()
        self.dem_head = nn.Sequential(
            nn.Conv2d(1, feat_dim, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, 1, 1),
        )
        self.support_head = nn.Sequential(
            nn.Conv2d(support_channels, feat_dim, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, 1, 1),
        )
        self.blocks = nn.ModuleList([
            AttentionBlock(feat_dim, num_heads) for _ in range(num_blocks)
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_dim*2, feat_dim, 1), nn.ReLU(inplace=True),
            nn.Conv2d(feat_dim, 1, 3, 1, 1),
        )

    def forward(self, dem, support):
        d = self.dem_head(dem)
        s = self.support_head(support)
        x = d + s
        for block in self.blocks:
            x = block(x)
        return self.fuse(torch.cat([x, s], dim=1))


def main():
    print('=' * 60)
    print('DS-HAT SR Inference: Copernicus 30m → 8m')
    print('=' * 60)

    # ── File check ────────────────────────────────────────────
    print('\nChecking input files...')
    all_ok = True
    for key in ['model_path', 'cop_path', 'ref_path']:
        p = CONFIG[key]
        ok = p.exists()
        mb = f'{p.stat().st_size/1e6:.1f} MB' if ok else 'MISSING'
        print(f'  {"OK" if ok else "MISSING":<8} {key:<15} {p.name}  {mb}')
        if not ok:
            all_ok = False
    if not all_ok:
        raise FileNotFoundError('Missing input files. Check CONFIG paths.')

    CONFIG['out_path'].parent.mkdir(exist_ok=True)

    # ── Device ────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\nDevice: {device}')
    if device.type == 'cpu':
        print('  Running on CPU — inference will take ~10-20 min')

    # ── Load model ────────────────────────────────────────────
    print('\nLoading model...')
    model = DS_HAT_DEM().to(device)
    ckpt  = torch.load(str(CONFIG['model_path']),
                        map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(
        ckpt['model_state_dict'], strict=False)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters : {n_params:,}')
    print(f'  Epoch      : {ckpt["epoch"]}')
    print(f'  Val loss   : {ckpt["val_loss"]:.4f}')
    if missing:
        print(f'  WARNING: {len(missing)} missing keys')
    if unexpected:
        print(f'  WARNING: {len(unexpected)} unexpected keys')

    # ── Reference grid ────────────────────────────────────────
    print('\nLoading reference grid...')
    with rasterio.open(str(CONFIG['ref_path'])) as ref:
        dst_crs       = ref.crs
        dst_transform = ref.transform
        dst_height    = ref.height
        dst_width     = ref.width
        hma_profile   = ref.profile.copy()
    print(f'  Grid: {dst_height} x {dst_width}')
    print(f'  CRS : {dst_crs}')

    # ── Load Copernicus ───────────────────────────────────────
    print('\nLoading Copernicus GLO-30...')
    cop = np.empty((dst_height, dst_width), dtype='float32')
    with rasterio.open(str(CONFIG['cop_path'])) as src:
        rio_reproject(
            source        = rasterio.band(src, 1),
            destination   = cop,
            src_transform = src.transform,
            src_crs       = src.crs,
            dst_transform = dst_transform,
            dst_crs       = dst_crs,
            resampling    = Resampling.bilinear,
            src_nodata    = src.nodata,
            dst_nodata    = np.nan,
        )
    print(f'  Shape: {cop.shape}')
    print(f'  Range: {np.nanmin(cop):.1f} – {np.nanmax(cop):.1f} m')
    gc.collect()

    # ── Sliding window inference ──────────────────────────────
    PATCH  = CONFIG['patch_size']
    STRIDE = CONFIG['stride']

    sr_output = np.zeros((dst_height, dst_width), dtype='float32')
    count_map = np.zeros((dst_height, dst_width), dtype='float32')

    rows  = list(range(0, dst_height - PATCH + 1, STRIDE))
    cols  = list(range(0, dst_width  - PATCH + 1, STRIDE))
    total = len(rows) * len(cols)

    print(f'\nRunning inference...')
    print(f'  Patches: {total:,}  (patch={PATCH}, stride={STRIDE})')

    done = 0
    with torch.no_grad():
        for r in rows:
            for c in cols:
                patch = cop[r:r+PATCH, c:c+PATCH]

                if np.isnan(patch).mean() > 0.5:
                    done += 1
                    continue

                p_mean   = float(np.nanmean(patch))
                p_std    = float(np.nanstd(patch)) + 1e-6
                norm     = np.nan_to_num(
                    (patch - p_mean) / p_std, nan=0.0).astype('float32')

                inp = torch.tensor(norm[None, None],
                                    dtype=torch.float32, device=device)
                sup = torch.zeros(1, 10, PATCH, PATCH,
                                   dtype=torch.float32, device=device)

                pred        = model(inp, sup).squeeze().cpu().numpy()
                pred_denorm = (pred * p_std + p_mean).astype('float32')

                sr_output[r:r+PATCH, c:c+PATCH] += pred_denorm
                count_map[r:r+PATCH, c:c+PATCH] += 1.0
                done += 1

                if done % 5000 == 0:
                    pct = done / total * 100
                    print(f'  Progress: {done:,}/{total:,} ({pct:.1f}%)')

    valid = count_map > 0
    sr_output[valid]  /= count_map[valid]
    sr_output[~valid]  = np.nan
    gc.collect()

    print(f'\nInference complete: {done:,} patches')
    print(f'SR range: {np.nanmin(sr_output):.1f} – {np.nanmax(sr_output):.1f} m')

    # ── Save ──────────────────────────────────────────────────
    hma_profile.update(
        dtype='float32', count=1, nodata=np.nan,
        compress='deflate', predictor=3,
        tiled=True, blockxsize=256, blockysize=256,
    )
    with rasterio.open(str(CONFIG['out_path']), 'w', **hma_profile) as dst:
        dst.write(sr_output, 1)

    mb = CONFIG['out_path'].stat().st_size / 1e6
    print(f'\nSaved: {CONFIG["out_path"]}  ({mb:.1f} MB)')
    print('\nNext step: run validate.py')


if __name__ == '__main__':
    main()
