#!/usr/bin/env python3
"""
CRPAG: Conditional Residual Pyramid Attentional Generator
Clean standalone script — cells 36-42 of the original notebook, bugs fixed.
Outputs: Filled_DEM_CRPAG.tif
"""
import matplotlib
matplotlib.use('Agg')   # non-interactive — saves plots to files, no popup needed
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
import tensorflow as tf
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose, concatenate,
                                     Layer, BatchNormalization, LeakyReLU, Add, Multiply)
from tensorflow.keras.models import Model
import warnings, random
warnings.filterwarnings('ignore')

print(f"TensorFlow: {tf.__version__}  |  Rasterio: {rasterio.__version__}")

# ── Paths ─────────────────────────────────────────────────────────────────────
SMALL_DEM  = '/Users/haranvs/Downloads/IITJ/area/Clipped_HMA.tif'
LARGE_DEM  = '/Users/haranvs/Downloads/Claude_IITJ/outputs/HMA_8m_FABDEM_filled.tif'
SENTINEL   = '/Users/haranvs/Downloads/IITJ/area/Clipped_Sentinel.tif'
OUTPUT_TIF = '/Users/haranvs/Downloads/IITJ/CRPAG_clipped_filled.tif'

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n── Step 1: Load Data ───────────────────────────────────────────────────")
with rasterio.open(SMALL_DEM) as src:
    small_dem  = src.read(1).astype('float32')
    small_meta = src.meta.copy()
    small_transform = src.transform
    small_crs  = src.crs
    nodata_val = src.nodata
    print(f"  Small DEM : {src.shape}  nodata={nodata_val}  CRS={src.crs}")

with rasterio.open(LARGE_DEM) as src:
    large_dem = src.read(1).astype('float32')
    print(f"  Large DEM : {src.shape}")

# Reproject Sentinel to match small DEM grid
sentinel = np.zeros_like(small_dem, dtype='float32')
with rasterio.open(SENTINEL) as src:
    reproject(
        rasterio.band(src, 1),          # band 1 (file has only 1 band)
        sentinel,
        src_transform=src.transform,
        src_crs=src.crs if src.crs else small_crs,
        dst_transform=small_transform,
        dst_crs=small_crs if small_crs else src.crs,
        resampling=Resampling.cubic,
    )
    print(f"  Sentinel  : {src.shape}  → reprojected to {small_dem.shape}")

# ── 2. Void mask & normalisation ──────────────────────────────────────────────
print("\n── Step 2: Void Mask & Normalisation ──────────────────────────────────")
# Build void mask: nodata value OR nan OR extreme values
if nodata_val is not None:
    small_void_mask = (small_dem == nodata_val) | np.isnan(small_dem)
else:
    small_void_mask = np.isnan(small_dem) | (small_dem < -500) | (small_dem > 9000)

large_void_mask = np.isnan(large_dem) | (large_dem < -500) | (large_dem > 9000)
small_valid_mask = ~small_void_mask
large_valid_mask = ~large_void_mask

print(f"  Small DEM void: {small_void_mask.sum():,} px ({small_void_mask.mean():.1%})")
print(f"  Large DEM void: {large_void_mask.sum():,} px ({large_void_mask.mean():.1%})")

def safe_normalize(data, valid_mask):
    """MinMax normalise valid pixels; set invalid to 0."""
    scaler = MinMaxScaler()
    norm = np.zeros_like(data, dtype='float32')
    if valid_mask.sum() > 0:
        norm[valid_mask] = scaler.fit_transform(
            data[valid_mask].reshape(-1, 1)).flatten()
    return norm, scaler

small_norm, small_scaler = safe_normalize(small_dem, small_valid_mask)
large_norm, _            = safe_normalize(large_dem, large_valid_mask)
sentinel_norm, _         = safe_normalize(sentinel, sentinel > 0)

print(f"  NaNs after normalise — small:{np.isnan(small_norm).sum()}  "
      f"large:{np.isnan(large_norm).sum()}  sentinel:{np.isnan(sentinel_norm).sum()}")

# ── 3. Model architecture ─────────────────────────────────────────────────────
print("\n── Step 3: Build CRPAG Model ───────────────────────────────────────────")

class ICAM(Layer):
    """Improved Channel Attention Module."""
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = input_shape[0][-1]
        self.channel_align = Conv2D(channels, 1, padding='same')
        self.shared_mlp = tf.keras.Sequential([
            Conv2D(max(1, channels // self.ratio), 1, activation='relu'),
            Conv2D(channels, 1, activation='sigmoid')
        ])

    def call(self, inputs):
        dem_feat, img_feat = inputs
        if dem_feat.shape[-1] != img_feat.shape[-1]:
            img_feat = self.channel_align(img_feat)
        combined = Add()([dem_feat, img_feat])
        weights = self.shared_mlp(
            tf.reduce_mean(combined, axis=[1, 2], keepdims=True))
        return Multiply()([dem_feat, weights])


class TFG_RPAB(Layer):
    """Residual Pyramid Attention Block."""
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        f = self.filters
        self.conv1     = Conv2D(f, 3, padding='same')
        self.conv2     = Conv2D(f, 3, padding='same')
        self.pyr_convs = [Conv2D(f, 3, padding='same') for _ in range(3)]
        self.attention = Conv2D(f, 1, activation='sigmoid')

    def call(self, x):
        x = LeakyReLU(0.2)(self.conv1(x))
        x = self.conv2(x)
        pyramid = Add()([c(x) for c in self.pyr_convs])
        attn = self.attention(pyramid)
        return Multiply()([x, attn])


def build_generator():
    dem_inp = Input(shape=(256, 256, 1))
    sen_inp = Input(shape=(256, 256, 1))
    # DEM encoder
    x = Conv2D(64, 4, strides=2, padding='same')(dem_inp)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(128, 4, strides=2, padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.2)(x)
    # Sentinel encoder
    y = Conv2D(64, 4, strides=2, padding='same')(sen_inp)
    y = LeakyReLU(0.2)(y)
    y = Conv2D(128, 4, strides=2, padding='same')(y)
    y = BatchNormalization()(y)
    y = LeakyReLU(0.2)(y)
    # Fusion
    fused = concatenate([x, y])
    fused = ICAM()([fused, y])
    fused = TFG_RPAB(128)(fused)
    fused = TFG_RPAB(128)(fused)
    # Decoder
    x = Conv2DTranspose(64, 4, strides=2, padding='same')(fused)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.2)(x)
    x = Conv2DTranspose(1, 4, strides=2, padding='same', activation='sigmoid')(x)
    return Model(inputs=[dem_inp, sen_inp], outputs=x)

generator = build_generator()
generator.summary()

# ── 4. Training data ──────────────────────────────────────────────────────────
print("\n── Step 4: Prepare Training Patches ───────────────────────────────────")

def prepare_training_data(dem, sentinel, target, patch_size=256, stride=128):
    patches_dem, patches_sen, patches_tgt = [], [], []
    h, w = dem.shape
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            pd_ = dem[i:i+patch_size, j:j+patch_size].copy()
            ps_ = sentinel[i:i+patch_size, j:j+patch_size].copy()
            pt_ = target[i:i+patch_size, j:j+patch_size].copy()
            # random flips
            if random.random() < 0.5: pd_, ps_, pt_ = [np.flip(a, 0) for a in [pd_, ps_, pt_]]
            if random.random() < 0.5: pd_, ps_, pt_ = [np.flip(a, 1) for a in [pd_, ps_, pt_]]
            patches_dem.append(pd_); patches_sen.append(ps_); patches_tgt.append(pt_)
    X_d = np.expand_dims(np.stack(patches_dem), -1).astype('float32')
    X_s = np.expand_dims(np.stack(patches_sen), -1).astype('float32')
    y_t = np.expand_dims(np.stack(patches_tgt), -1).astype('float32')
    return X_d, X_s, y_t

X_dem, X_sen, y_train = prepare_training_data(small_norm, sentinel_norm, large_norm)
print(f"  Patches — X_dem:{X_dem.shape}  X_sen:{X_sen.shape}  y:{y_train.shape}")
print(f"  NaNs — X_dem:{np.isnan(X_dem).sum()}  X_sen:{np.isnan(X_sen).sum()}  y:{np.isnan(y_train).sum()}")

# ── 5. Train ──────────────────────────────────────────────────────────────────
print("\n── Step 5: Train (100 epochs) ──────────────────────────────────────────")
generator.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002, clipvalue=1.0),
    loss='mae', metrics=['mse'])

history = generator.fit(
    [X_dem, X_sen], y_train,
    batch_size=16, epochs=100,
    validation_split=0.2, verbose=1)

# Save loss plot
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Training Loss'); plt.xlabel('Epoch'); plt.ylabel('MAE')
plt.legend(); plt.tight_layout()
plt.savefig('crpag_loss.png', dpi=100)
plt.close()
print("  Loss plot saved: crpag_loss.png")

# ── 6. Tiled void filling ──────────────────────────────────────────────────────
print("\n── Step 6: Tiled Void Filling ──────────────────────────────────────────")

def tiled_prediction(model, dem, sentinel, tile_size=256, overlap=64):
    h, w   = dem.shape
    output = np.zeros((h, w), 'float32')
    counts = np.zeros((h, w), 'int32')
    step   = tile_size - overlap
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, y2 = y, min(y + tile_size, h)
            x1, x2 = x, min(x + tile_size, w)
            dt = dem[y1:y2, x1:x2]
            st = sentinel[y1:y2, x1:x2]
            py, px = tile_size - (y2-y1), tile_size - (x2-x1)
            dt = np.pad(dt, ((0, py), (0, px)), mode='reflect')
            st = np.pad(st, ((0, py), (0, px)), mode='reflect')
            pred = model.predict(
                [dt[np.newaxis, ..., np.newaxis],
                 st[np.newaxis, ..., np.newaxis]], verbose=0)[0, ..., 0]
            pred = pred[:y2-y1, :x2-x1]
            output[y1:y2, x1:x2] += pred
            counts[y1:y2, x1:x2] += 1
        print(f"\r  row {y}/{h}", end='', flush=True)
    print()
    counts[counts == 0] = 1
    return output / counts

filled_norm = tiled_prediction(generator, small_norm, sentinel_norm)

# Blend: keep original where valid, use model prediction in voids only
filled_norm_blend = np.where(small_void_mask, filled_norm, small_norm)

# Denormalise back to metres
filled = small_scaler.inverse_transform(
    filled_norm_blend.reshape(-1, 1)).reshape(filled_norm_blend.shape).astype('float32')

print(f"  Filled DEM range: {filled.min():.0f} – {filled.max():.0f} m")

# ── 7. Validation metrics ─────────────────────────────────────────────────────
print("\n── Step 7: Validation Metrics ──────────────────────────────────────────")
original_dem = small_scaler.inverse_transform(
    small_norm.reshape(-1, 1)).reshape(small_norm.shape)

# On non-void pixels (reconstruction fidelity)
orig_valid   = original_dem[small_valid_mask]
filled_valid = filled[small_valid_mask]
mae  = np.mean(np.abs(orig_valid - filled_valid))
rmse = np.sqrt(np.mean((orig_valid - filled_valid) ** 2))
r2   = r2_score(orig_valid, filled_valid)
print(f"  Reconstruction (non-void pixels):")
print(f"    MAE={mae:.2f}m   RMSE={rmse:.2f}m   R²={r2:.3f}")
print(f"  Elevation range in voids (filled): "
      f"{filled[small_void_mask].min():.0f}–{filled[small_void_mask].max():.0f} m")

# Save visualisation
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(original_dem, cmap='terrain'); axes[0].set_title('Original DEM'); axes[0].axis('off')
axes[1].imshow(filled,       cmap='terrain'); axes[1].set_title('Filled DEM');   axes[1].axis('off')
diff = filled - original_dem
im = axes[2].imshow(diff, cmap='coolwarm', vmin=-50, vmax=50)
axes[2].set_title('Difference (Filled − Original)'); axes[2].axis('off')
plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label='metres')
plt.tight_layout()
plt.savefig('crpag_result.png', dpi=150)
plt.close()
print("  Result plot saved: crpag_result.png")

# ── 8. Export GeoTIFF ─────────────────────────────────────────────────────────
print("\n── Step 8: Export ──────────────────────────────────────────────────────")
out_meta = small_meta.copy()
out_meta.update(dtype='float32', count=1, nodata=np.nan)
with rasterio.open(OUTPUT_TIF, 'w', **out_meta) as dst:
    dst.write(filled, 1)
print(f"  Saved: {OUTPUT_TIF}")
print("\nDone.")
