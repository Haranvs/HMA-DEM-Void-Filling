#!/usr/bin/env python3
"""Generate the Colab notebook for conservative residual DEM super-resolution."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Step3_Residual_CNN_Himalaya_Training.ipynb"


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


cells = [
    markdown(
        """
# Step 3 - Conservative Residual CNN for Himalayan DEM Refinement

This notebook trains a lightweight residual CNN using the real Copernicus GLO-30 DEM aligned to the HMA 8m grid.

The model predicts a bounded correction:

`refined_dem = copernicus_bilinear + learned_residual`

Original valid HMA pixels are trusted targets with weight `1.0`. Original-HMA void pixels use Copernicus bilinear as weak pseudo-targets with weight `0.05`, preventing unconstrained terrain invention.
"""
    ),
    code(
        """
# CELL 1: Install dependencies, mount Drive, and import libraries
!pip -q install rasterio scipy scikit-learn matplotlib tqdm

from google.colab import drive
drive.mount('/content/drive')

import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import sobel
from sklearn.metrics import r2_score
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', DEVICE)
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"""
    ),
    code(
        """
# CELL 2: Resolve Drive inputs and configure training
DRIVE = Path('/content/drive/MyDrive')

def first_existing(candidates):
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError('None of these files exists:\\n' + '\\n'.join(str(p) for p in candidates))

BASE = first_existing([DRIVE / 'Area', DRIVE / 'area'])
OUT_DIR = BASE / 'residual_cnn_outputs'
OUT_DIR.mkdir(parents=True, exist_ok=True)

HMA_PATH = first_existing([BASE / 'Clipped_HMA.tif'])
COP30_PATH = first_existing([
    BASE / 'Copernicus_GLO30_full_coverage.tif',
    BASE / 'Copernicus_GLO30.tif',
])

ALIGNED_COP_PATH = OUT_DIR / 'Copernicus_GLO30_bilinear_on_HMA8m_grid.tif'
HYBRID_PATH = OUT_DIR / 'HMA_8m_Hybrid_Original_Copernicus.tif'
SOURCE_MAP_PATH = OUT_DIR / 'HMA_8m_Hybrid_source_map.tif'
BEST_MODEL_PATH = OUT_DIR / 'residual_cnn_best.pt'
FINAL_DEM_PATH = OUT_DIR / 'HMA_8m_ResidualCNN_Refined.tif'
REPORT_PATH = OUT_DIR / 'residual_cnn_validation_report.json'
CURVE_PATH = OUT_DIR / 'residual_cnn_training_curve.png'

PATCH_SIZE = 64
STRIDE = 32
TRAIN_FRACTION = 0.80
MIN_TRUSTED_FRACTION = 0.10
MAX_TRAIN_PATCHES = 6000
MAX_VAL_PATCHES = 1500
VOID_WEIGHT = 0.05
RESIDUAL_LIMIT_M = 150.0

EPOCHS = 60
BATCH_SIZE = 8
LR = 2e-4
EARLY_STOPPING_PATIENCE = 12
NUM_WORKERS = 2

print('Base folder:', BASE)
print('HMA:', HMA_PATH)
print('Copernicus:', COP30_PATH)
print('Outputs:', OUT_DIR)
"""
    ),
    code(
        """
# CELL 3: Align full-coverage Copernicus GLO-30 to the HMA 8m grid and build hybrid baseline
def valid_values(arr, nodata):
    valid = np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
        valid &= arr != nodata
    return valid & (arr > -1000) & (arr < 9000)

with rasterio.open(HMA_PATH) as src:
    hma = src.read(1).astype('float32')
    hma_valid = valid_values(hma, src.nodata)
    profile = src.profile.copy()
    shape = (src.height, src.width)
    transform = src.transform
    crs = src.crs

cop = np.full(shape, np.nan, dtype='float32')
with rasterio.open(COP30_PATH) as src:
    raw = src.read(1).astype('float32')
    raw[~valid_values(raw, src.nodata)] = np.nan
    reproject(
        source=raw,
        destination=cop,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=crs,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

cop_valid = valid_values(cop, np.nan)
if not cop_valid.all():
    raise RuntimeError(
        f'Copernicus still has {int((~cop_valid).sum()):,} missing HMA-grid pixels. '
        'Download the buffered full-coverage raster before training.'
    )

hybrid = np.where(hma_valid, hma, cop).astype('float32')
source_map = np.where(hma_valid, 1, 2).astype('uint8')  # 1=trusted HMA, 2=Copernicus fill

float_profile = profile.copy()
float_profile.update(dtype='float32', count=1, nodata=np.nan, compress='deflate', predictor=3)
with rasterio.open(ALIGNED_COP_PATH, 'w', **float_profile) as dst:
    dst.write(cop, 1)
with rasterio.open(HYBRID_PATH, 'w', **float_profile) as dst:
    dst.write(hybrid, 1)

source_profile = profile.copy()
source_profile.update(dtype='uint8', count=1, nodata=0, compress='deflate')
with rasterio.open(SOURCE_MAP_PATH, 'w', **source_profile) as dst:
    dst.write(source_map, 1)

print('Grid shape:', shape)
print('Trusted HMA pixels:', f'{hma_valid.mean() * 100:.2f}%')
print('Copernicus-filled pixels:', f'{(~hma_valid).mean() * 100:.2f}%')
print('Saved hybrid:', HYBRID_PATH)
"""
    ),
    code(
        """
# CELL 4: Generate spatially separated patch coordinates
height, width = shape
split_col = int(width * TRAIN_FRACTION)
train_coords, val_coords = [], []

for row in range(0, height - PATCH_SIZE + 1, STRIDE):
    for col in range(0, width - PATCH_SIZE + 1, STRIDE):
        trusted_fraction = float(hma_valid[row:row + PATCH_SIZE, col:col + PATCH_SIZE].mean())
        if trusted_fraction < MIN_TRUSTED_FRACTION:
            continue
        if col + PATCH_SIZE <= split_col:
            train_coords.append((row, col))
        elif col >= split_col:
            val_coords.append((row, col))

rng = np.random.default_rng(SEED)
rng.shuffle(train_coords)
rng.shuffle(val_coords)
train_coords = train_coords[:MAX_TRAIN_PATCHES]
val_coords = val_coords[:MAX_VAL_PATCHES]

if not train_coords or not val_coords:
    raise RuntimeError('No qualifying train or validation patches found. Reduce MIN_TRUSTED_FRACTION.')

print('Train patches:', len(train_coords))
print('Validation patches:', len(val_coords))
print('Spatial split column:', split_col, 'of', width)
"""
    ),
    code(
        """
# CELL 5: On-the-fly weighted residual dataset
class ResidualPatchDataset(Dataset):
    def __init__(self, cop, hma, hma_valid, coords, augment=False):
        self.cop = cop
        self.hma = hma
        self.hma_valid = hma_valid
        self.coords = coords
        self.augment = augment

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        row, col = self.coords[idx]
        sl = np.s_[row:row + PATCH_SIZE, col:col + PATCH_SIZE]
        cop_patch = self.cop[sl].copy()
        valid_patch = self.hma_valid[sl].copy()
        target_patch = np.where(valid_patch, self.hma[sl], cop_patch).astype('float32')

        center = float(cop_patch.mean())
        scale = max(float(cop_patch.std()), 20.0)
        z = (cop_patch - center) / scale
        gx = sobel(cop_patch, axis=1, mode='nearest') / (8.0 * 8.0 * scale)
        gy = sobel(cop_patch, axis=0, mode='nearest') / (8.0 * 8.0 * scale)
        x = np.stack([z, gx, gy]).astype('float32')

        residual = np.clip(target_patch - cop_patch, -RESIDUAL_LIMIT_M, RESIDUAL_LIMIT_M)
        y = (residual / scale)[None].astype('float32')
        weights = np.where(valid_patch, 1.0, VOID_WEIGHT)[None].astype('float32')

        if self.augment:
            if random.random() < 0.5:
                x, y, weights = x[:, :, ::-1], y[:, :, ::-1], weights[:, :, ::-1]
                x[1] *= -1
            if random.random() < 0.5:
                x, y, weights = x[:, ::-1, :], y[:, ::-1, :], weights[:, ::-1, :]
                x[2] *= -1

        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(np.ascontiguousarray(weights)),
            torch.tensor(scale, dtype=torch.float32),
        )

train_ds = ResidualPatchDataset(cop, hma, hma_valid, train_coords, augment=True)
val_ds = ResidualPatchDataset(cop, hma, hma_valid, val_coords, augment=False)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

x, y, w, scale = train_ds[0]
print('Input channels:', x.shape, 'Target:', y.shape, 'Weights:', w.shape)
print('Weights present:', torch.unique(w).tolist())
"""
    ),
    code(
        """
# CELL 6: Lightweight residual CNN
class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.1 * self.body(x)


class DEMResidualCNN(nn.Module):
    def __init__(self, channels=64, blocks=8):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.tail = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )

    def forward(self, x):
        return self.tail(self.body(self.head(x)))


model = DEMResidualCNN().to(DEVICE)
parameter_count = sum(p.numel() for p in model.parameters())
print('Trainable parameters:', f'{parameter_count:,}')
"""
    ),
    code(
        """
# CELL 7: Weighted terrain-preserving loss and validation
def weighted_residual_loss(pred, target, weight):
    pixel_loss = (F.smooth_l1_loss(pred, target, reduction='none') * weight).sum() / weight.sum().clamp_min(1.0)

    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    targ_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    targ_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    wx = torch.minimum(weight[:, :, :, 1:], weight[:, :, :, :-1])
    wy = torch.minimum(weight[:, :, 1:, :], weight[:, :, :-1, :])
    grad_loss = (
        (torch.abs(pred_dx - targ_dx) * wx).sum() + (torch.abs(pred_dy - targ_dy) * wy).sum()
    ) / (wx.sum() + wy.sum()).clamp_min(1.0)
    return 0.8 * pixel_loss + 0.2 * grad_loss


@torch.no_grad()
def validation_loss():
    model.eval()
    total, count = 0.0, 0
    for x, y, weight, _ in val_loader:
        x, y, weight = x.to(DEVICE), y.to(DEVICE), weight.to(DEVICE)
        loss = weighted_residual_loss(model(x), y, weight)
        total += float(loss.item()) * x.size(0)
        count += x.size(0)
    return total / max(count, 1)
"""
    ),
    code(
        """
# CELL 8: Stable Colab training loop with AMP, early stopping, and checkpoints
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
use_amp = DEVICE.type == 'cuda'
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

history = {'train_loss': [], 'val_loss': [], 'lr': []}
best_val = float('inf')
epochs_without_improvement = 0
epochs_completed = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    running, seen = 0.0, 0
    for x, y, weight, _ in tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}'):
        x, y, weight = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True), weight.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=use_amp):
            pred = model(x)
            loss = weighted_residual_loss(pred, y, weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running += float(loss.item()) * x.size(0)
        seen += x.size(0)

    train_loss = running / max(seen, 1)
    val_loss = validation_loss()
    lr_now = optimizer.param_groups[0]['lr']
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['lr'].append(lr_now)
    epochs_completed = epoch

    if val_loss < best_val:
        best_val = val_loss
        epochs_without_improvement = 0
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'best_val': best_val}, BEST_MODEL_PATH)
    else:
        epochs_without_improvement += 1

    if epoch == 1 or epoch % 5 == 0:
        print(f'Epoch {epoch:03d}: train={train_loss:.7f}, val={val_loss:.7f}, lr={lr_now:.7g}, best={best_val:.7f}')
    if epoch % 20 == 0:
        torch.save({'model': model.state_dict(), 'epoch': epoch}, OUT_DIR / f'residual_cnn_epoch_{epoch:03d}.pt')

    scheduler.step()
    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
        print('Early stopping at epoch', epoch)
        break

(OUT_DIR / 'training_history.json').write_text(json.dumps(history, indent=2))
checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint['model'])
print('Loaded best model from epoch:', checkpoint['epoch'])
print('Best validation loss:', checkpoint['best_val'])
"""
    ),
    code(
        """
# CELL 9: Plot training curve
plt.figure(figsize=(7, 4), dpi=130)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Spatial validation')
plt.xlabel('Epoch')
plt.ylabel('Weighted loss')
plt.title('Residual CNN training curve')
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(CURVE_PATH, bbox_inches='tight')
plt.show()
print('Saved:', CURVE_PATH)
"""
    ),
    code(
        """
# CELL 10: Sliding-window inference on the full study area
def starts(length, patch_size, overlap):
    step = patch_size - overlap
    positions = list(range(0, max(length - patch_size + 1, 1), step))
    last = max(length - patch_size, 0)
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


@torch.no_grad()
def full_inference(cop_dem, overlap=32):
    model.eval()
    output_sum = np.zeros_like(cop_dem, dtype='float32')
    weight_sum = np.zeros_like(cop_dem, dtype='float32')
    window_1d = np.hanning(PATCH_SIZE).astype('float32')
    blend = np.maximum(np.outer(window_1d, window_1d), 1e-3)
    rows = starts(cop_dem.shape[0], PATCH_SIZE, overlap)
    cols = starts(cop_dem.shape[1], PATCH_SIZE, overlap)
    total = len(rows) * len(cols)

    for index, (row, col) in enumerate(tqdm([(r, c) for r in rows for c in cols], desc='Inference patches'), 1):
        patch = cop_dem[row:row + PATCH_SIZE, col:col + PATCH_SIZE]
        center = float(patch.mean())
        scale = max(float(patch.std()), 20.0)
        z = (patch - center) / scale
        gx = sobel(patch, axis=1, mode='nearest') / (8.0 * 8.0 * scale)
        gy = sobel(patch, axis=0, mode='nearest') / (8.0 * 8.0 * scale)
        x = torch.from_numpy(np.stack([z, gx, gy])[None].astype('float32')).to(DEVICE)
        residual_m = model(x).detach().cpu().numpy()[0, 0] * scale
        residual_m = np.clip(residual_m, -RESIDUAL_LIMIT_M, RESIDUAL_LIMIT_M)
        refined = patch + residual_m
        output_sum[row:row + PATCH_SIZE, col:col + PATCH_SIZE] += refined * blend
        weight_sum[row:row + PATCH_SIZE, col:col + PATCH_SIZE] += blend

    return output_sum / np.maximum(weight_sum, 1e-6)


refined = full_inference(cop)
with rasterio.open(FINAL_DEM_PATH, 'w', **float_profile) as dst:
    dst.write(refined.astype('float32'), 1)
print('Saved refined DEM:', FINAL_DEM_PATH)
print('Output range:', float(refined.min()), float(refined.max()))
"""
    ),
    code(
        """
# CELL 11: Honest spatial holdout evaluation on trusted original-HMA pixels
val_region = np.zeros(shape, dtype=bool)
val_region[:, split_col:] = True
eval_mask = val_region & hma_valid & np.isfinite(refined) & np.isfinite(cop)

def metrics(pred, truth, mask):
    p, t = pred[mask], truth[mask]
    error = p - t
    return {
        'N_pixels': int(mask.sum()),
        'MAE_m': float(np.mean(np.abs(error))),
        'RMSE_m': float(np.sqrt(np.mean(error ** 2))),
        'Bias_m': float(np.mean(error)),
        'P95_abs_error_m': float(np.percentile(np.abs(error), 95)),
        'R2': float(r2_score(t, p)),
    }

report = {
    'validation_mode': 'rightmost_20_percent_spatial_holdout_on_original_valid_HMA',
    'baseline_copernicus_bilinear': metrics(cop, hma, eval_mask),
    'residual_cnn_refined': metrics(refined, hma, eval_mask),
    'model_parameters': int(parameter_count),
    'epochs_completed': int(epochs_completed),
    'best_val_loss': float(best_val),
    'trusted_pixel_weight': 1.0,
    'void_pseudo_target_weight': VOID_WEIGHT,
}
REPORT_PATH.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print('\\nSaved report:', REPORT_PATH)
print('\\nNEXT: Download the refined GeoTIFF and validate it against ICESat-2 before using it for susceptibility mapping.')
"""
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, indent=2))
print(f"Saved {OUT}")

