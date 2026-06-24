
# ═══════════════════════════════════════════════════════════════════════════════
# CRPAG Void Fill — HMA Tile-503 (12500×12500)  ·  Memory-Optimised for T4/A100
# ═══════════════════════════════════════════════════════════════════════════════
# HOW TO USE
#   1. Runtime → Change runtime type → GPU (T4 minimum)
#   2. Upload to Google Drive/IITJ/ :
#        HMA_DEM8m_MOS_20170716_tile-503.tif
#        Copernicus_GLO30_tile503.tif
#        tile503_ALOS.tif              (from Mac script)
#        S2_B08.tif                    (from Claude_IITJ/data_s2_tile503/)
#   3. Paste this entire block into one cell and run.
#
# OUTPUTS (saved to Drive/IITJ/):
#   tile503_CRPAG_COP.tif   — CRPAG filled with Copernicus reference
#   tile503_CRPAG_ALOS.tif  — CRPAG filled with ALOS reference
# ═══════════════════════════════════════════════════════════════════════════════

# ── 0. Install & mount ────────────────────────────────────────────────────────
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'rasterio', 'scikit-learn', 'tensorflow'], check=True)

from google.colab import drive
drive.mount('/content/drive', force_remount=False)

import os, gc, random, time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.layers import (Input, Conv2D, Conv2DTranspose, concatenate,
                                     Layer, BatchNormalization, LeakyReLU, Add, Multiply)
from tensorflow.keras.models import Model
import warnings; warnings.filterwarnings('ignore')

# ── 1. Config ─────────────────────────────────────────────────────────────────
DRIVE      = '/content/drive/MyDrive/IITJ'
HMA_PATH   = f'{DRIVE}/HMA_DEM8m_MOS_20170716_tile-503.tif'
COP_PATH   = f'{DRIVE}/Copernicus_GLO30_tile503.tif'
ALOS_PATH  = f'{DRIVE}/tile503_ALOS.tif'
SEN_PATH   = f'{DRIVE}/S2_B08.tif'
OUT_COP    = f'{DRIVE}/tile503_CRPAG_COP.tif'
OUT_ALOS   = f'{DRIVE}/tile503_CRPAG_ALOS.tif'

PATCH_SIZE = 128     # 128×128 uses 4× less RAM than 256×256
N_PATCHES  = 1500    # enough for good generalisation
EPOCHS     = 60
BATCH_SIZE = 32
TILE_INF   = 128     # MUST equal PATCH_SIZE — model input shape is fixed at training size
OVERLAP    = 16      # inference overlap
BATCH_INF  = 64     # tiles per inference batch — speeds up GPU throughput

# ── 2. GPU check ──────────────────────────────────────────────────────────────
print(f'TensorFlow {tf.__version__}')
gpus = tf.config.list_physical_devices('GPU')
print(f'GPUs: {gpus}')
if not gpus:
    raise RuntimeError('No GPU — Runtime → Change runtime type → GPU')
# Allow memory growth so TF doesn't grab all GPU RAM upfront
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)

# ── 3. Helpers ────────────────────────────────────────────────────────────────
def fill_nearest(a):
    a = np.array(a, dtype='float32'); bad = ~np.isfinite(a)
    if not bad.any(): return a
    _, idx = distance_transform_edt(bad, return_indices=True)
    return a[tuple(idx)].astype('float32')

def load_aligned_to(src_path, dst_T, dst_crs, H, W):
    """Reproject any raster onto the HMA Albers 8m grid. Returns float32."""
    out = np.full((H, W), np.nan, 'float32')
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, 1), out,
                  src_transform=s.transform, src_crs=s.crs,
                  dst_transform=dst_T, dst_crs=dst_crs,
                  resampling=Resampling.bilinear,
                  src_nodata=s.nodata, dst_nodata=np.nan)
    return out

def normalize_inplace(data, valid_mask):
    """MinMax-scale valid pixels; voids → 0. Returns (normed, scaler)."""
    scaler = MinMaxScaler()
    normed = np.zeros_like(data, 'float32')
    if valid_mask.sum() > 0:
        normed[valid_mask] = scaler.fit_transform(
            data[valid_mask].reshape(-1, 1)).ravel()
    return normed, scaler

def mem_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

def save_tif(arr, meta, path):
    m = meta.copy(); m.update(dtype='float32', count=1, nodata=np.nan)
    with rasterio.open(path, 'w', **m) as dst:
        dst.write(arr.astype('float32'), 1)
    sz = os.path.getsize(path) / 1e6
    print(f'  Saved → {os.path.basename(path)}  ({sz:.0f} MB)')

# ── 4. CRPAG model ────────────────────────────────────────────────────────────
class ICAM(Layer):
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs); self.ratio = ratio
    def build(self, input_shape):
        ch = input_shape[0][-1]
        self.align = Conv2D(ch, 1, padding='same')
        self.mlp   = tf.keras.Sequential([
            Conv2D(max(1, ch // self.ratio), 1, activation='relu'),
            Conv2D(ch, 1, activation='sigmoid')])
    def call(self, inputs):
        d, s = inputs
        if d.shape[-1] != s.shape[-1]: s = self.align(s)
        w = self.mlp(tf.reduce_mean(Add()([d, s]), axis=[1,2], keepdims=True))
        return Multiply()([d, w])

class TFG_RPAB(Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs); self.f = filters
    def build(self, input_shape):
        f = self.f
        self.c1  = Conv2D(f, 3, padding='same')
        self.c2  = Conv2D(f, 3, padding='same')
        self.pyr = [Conv2D(f, 3, padding='same') for _ in range(3)]
        self.att = Conv2D(f, 1, activation='sigmoid')
    def call(self, x):
        x = LeakyReLU(0.2)(self.c1(x)); x = self.c2(x)
        return Multiply()([x, self.att(Add()([c(x) for c in self.pyr]))])

def build_crpag(patch_size):
    P = patch_size
    d = Input((P, P, 1)); s = Input((P, P, 1))
    x = LeakyReLU(0.2)(Conv2D(64, 4, strides=2, padding='same')(d))
    x = LeakyReLU(0.2)(BatchNormalization()(Conv2D(128, 4, strides=2, padding='same')(x)))
    y = LeakyReLU(0.2)(Conv2D(64, 4, strides=2, padding='same')(s))
    y = LeakyReLU(0.2)(BatchNormalization()(Conv2D(128, 4, strides=2, padding='same')(y)))
    f = TFG_RPAB(128)(TFG_RPAB(128)(ICAM()([concatenate([x, y]), y])))
    x = LeakyReLU(0.2)(BatchNormalization()(Conv2DTranspose(64, 4, strides=2, padding='same')(f)))
    x = Conv2DTranspose(1, 4, strides=2, padding='same', activation='sigmoid')(x)
    return Model([d, s], x)

# ── 5. Main CRPAG function ─────────────────────────────────────────────────────
def run_crpag(large_dem_path, output_path, label):
    if os.path.exists(output_path):
        print(f'\nSKIP (exists): {os.path.basename(output_path)}'); return

    t0 = time.time()
    print(f'\n{"═"*60}')
    print(f'CRPAG + {label}')
    print(f'{"═"*60}')

    # ── A. Load HMA (small DEM with voids) ────────────────────────────────────
    print('A. Loading HMA...')
    with rasterio.open(HMA_PATH) as src:
        meta   = src.meta.copy()
        dst_T  = src.transform
        dst_C  = src.crs
        H, W   = src.height, src.width
        small  = src.read(1).astype('float32')
        nd     = src.nodata
    small[(small < -500) | (small > 9000)] = np.nan
    if nd is not None: small[small == nd] = np.nan
    void_mask  = np.isnan(small) | (small < -500) | (small > 9000)
    valid_mask = ~void_mask
    print(f'   {H}×{W}  void={void_mask.mean():.1%}  RAM={mem_gb():.1f}GB')

    # Normalise HMA; delete raw immediately
    small_norm, small_scaler = normalize_inplace(small, valid_mask)
    del small; gc.collect()
    print(f'   HMA normalised — raw deleted  RAM={mem_gb():.1f}GB')

    # ── B. Load reference DEM (large, fully filled) ───────────────────────────
    print(f'B. Loading reference ({label})...')
    large_raw = load_aligned_to(large_dem_path, dst_T, dst_C, H, W)
    large_raw[(large_raw < -500) | (large_raw > 9000)] = np.nan
    large_raw  = fill_nearest(large_raw)
    lv_mask    = np.isfinite(large_raw)
    large_norm, _ = normalize_inplace(large_raw, lv_mask)
    del large_raw, lv_mask; gc.collect()
    print(f'   Reference normalised — raw deleted  RAM={mem_gb():.1f}GB')

    # ── C. Load Sentinel-2 ────────────────────────────────────────────────────
    print('C. Loading Sentinel-2...')
    sen_raw = load_aligned_to(SEN_PATH, dst_T, dst_C, H, W)
    if np.nanmax(sen_raw) > 5.0: sen_raw /= 10000.0
    sen_raw[sen_raw <= 1e-6] = np.nan
    sen_raw = fill_nearest(sen_raw)
    sen_norm, _ = normalize_inplace(sen_raw, sen_raw > 0)
    del sen_raw; gc.collect()
    print(f'   Sentinel normalised — raw deleted  RAM={mem_gb():.1f}GB')

    # ── D. Sample patches (random, memory-aware) ──────────────────────────────
    print(f'D. Sampling {N_PATCHES} patches ({PATCH_SIZE}×{PATCH_SIZE})...')
    P = PATCH_SIZE
    Xd, Xs, Yt = [], [], []
    attempts = 0
    while len(Xd) < N_PATCHES and attempts < N_PATCHES * 20:
        attempts += 1
        i = random.randint(0, H - P)
        j = random.randint(0, W - P)
        pd_ = small_norm [i:i+P, j:j+P].copy()
        ps_ = sen_norm   [i:i+P, j:j+P].copy()
        pt_ = large_norm [i:i+P, j:j+P].copy()
        # Skip patches with almost no valid DEM data
        if (pd_ > 0).sum() < P * P * 0.05: continue
        if random.random() < 0.5: pd_, ps_, pt_ = [np.flip(a,0) for a in [pd_,ps_,pt_]]
        if random.random() < 0.5: pd_, ps_, pt_ = [np.flip(a,1) for a in [pd_,ps_,pt_]]
        Xd.append(pd_); Xs.append(ps_); Yt.append(pt_)

    Xd = np.expand_dims(np.stack(Xd), -1).astype('float32')
    Xs = np.expand_dims(np.stack(Xs), -1).astype('float32')
    Yt = np.expand_dims(np.stack(Yt), -1).astype('float32')
    print(f'   Patches: {Xd.shape}  RAM={mem_gb():.1f}GB')

    # Free large_norm — no longer needed after patches are built
    del large_norm; gc.collect()
    print(f'   large_norm freed  RAM={mem_gb():.1f}GB')

    # ── E. Build & train model ────────────────────────────────────────────────
    print('E. Building CRPAG model...')
    tf.keras.backend.clear_session(); gc.collect()
    model = build_crpag(PATCH_SIZE)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3, clipvalue=1.0),
        loss='mae', metrics=['mse'])
    model.summary(print_fn=lambda x: None)  # suppress verbose summary

    print(f'   Training {EPOCHS} epochs  (batch={BATCH_SIZE})...')
    cb = [
        tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(patience=6, factor=0.5, min_lr=1e-5, verbose=1),
    ]
    hist = model.fit([Xd, Xs], Yt,
                     batch_size=BATCH_SIZE, epochs=EPOCHS,
                     validation_split=0.15, verbose=1, callbacks=cb)

    # Save loss plot
    plt.figure(figsize=(9,4))
    plt.plot(hist.history['loss'],     label='Train')
    plt.plot(hist.history['val_loss'], label='Val')
    plt.title(f'CRPAG + {label}'); plt.xlabel('Epoch'); plt.ylabel('MAE')
    plt.legend(); plt.tight_layout()
    plot_path = output_path.replace('.tif', '_loss.png')
    plt.savefig(plot_path, dpi=100); plt.close()
    print(f'   Loss plot → {os.path.basename(plot_path)}')

    # Free patches — model is trained
    del Xd, Xs, Yt; gc.collect()
    print(f'   Patches freed  RAM={mem_gb():.1f}GB')

    # ── F. Batched tiled inference ────────────────────────────────────────────
    # TILE_INF must equal PATCH_SIZE (model input shape is fixed at training size)
    print(f'F. Inference ({TILE_INF}×{TILE_INF}, overlap={OVERLAP}, batch={BATCH_INF})...')
    out_norm = np.zeros((H, W), 'float32')
    cnt      = np.zeros((H, W), 'int32')
    step     = TILE_INF - OVERLAP

    # Collect all tile coordinates
    coords = []
    for yi in range(0, H, step):
        for xi in range(0, W, step):
            coords.append((yi, min(yi+TILE_INF,H), xi, min(xi+TILE_INF,W)))
    n_tiles = len(coords)
    print(f'   Total tiles: {n_tiles}')

    # Process in GPU batches for fast throughput
    for b0 in range(0, n_tiles, BATCH_INF):
        batch = coords[b0 : b0 + BATCH_INF]
        bd, bs = [], []
        for y1,y2,x1,x2 in batch:
            dt = small_norm[y1:y2, x1:x2]
            st = sen_norm  [y1:y2, x1:x2]
            py, px = TILE_INF-(y2-y1), TILE_INF-(x2-x1)
            bd.append(np.pad(dt, ((0,py),(0,px)), mode='reflect'))
            bs.append(np.pad(st, ((0,py),(0,px)), mode='reflect'))
        bd = np.stack(bd)[..., np.newaxis]   # (B, 128, 128, 1)
        bs = np.stack(bs)[..., np.newaxis]
        preds = model.predict([bd, bs], verbose=0)[..., 0]  # (B, 128, 128)
        for (y1,y2,x1,x2), p in zip(batch, preds):
            out_norm[y1:y2, x1:x2] += p[:y2-y1, :x2-x1]
            cnt      [y1:y2, x1:x2] += 1
        done = min(b0 + BATCH_INF, n_tiles)
        print(f'\r   {done}/{n_tiles} tiles ({done/n_tiles:.0%})', end='', flush=True)

    print()
    cnt[cnt == 0] = 1
    out_norm /= cnt
    del cnt, model, bd, bs, preds; gc.collect()

    # ── G. Denormalise & save ─────────────────────────────────────────────────
    print('G. Denormalising...')
    blended = np.where(void_mask, out_norm, small_norm)
    del out_norm, small_norm, sen_norm; gc.collect()

    filled = small_scaler.inverse_transform(
                 blended.reshape(-1,1)).reshape(H, W).astype('float32')
    filled = np.clip(filled, 0, 9000)
    del blended; gc.collect()

    void_filled = filled[void_mask]
    print(f'   Void fill range: {void_filled.min():.0f}–{void_filled.max():.0f}m')
    print(f'   Overall range  : {filled.min():.0f}–{filled.max():.0f}m')
    del void_filled

    save_tif(filled, meta, output_path)
    del filled; gc.collect()
    print(f'   Done in {(time.time()-t0)/60:.1f} min  RAM={mem_gb():.1f}GB')

# ── 6. Run both ───────────────────────────────────────────────────────────────
# Verify input files
print('\nChecking input files:')
for p in [HMA_PATH, COP_PATH, ALOS_PATH, SEN_PATH]:
    ok = os.path.exists(p)
    sz = f'{os.path.getsize(p)/1e6:.0f}MB' if ok else 'MISSING'
    print(f'  {"✓" if ok else "✗"} {os.path.basename(p):50s} {sz}')

# RUN 1 — Copernicus reference
run_crpag(COP_PATH, OUT_COP, 'Copernicus')

# RUN 2 — ALOS reference
if os.path.exists(ALOS_PATH):
    run_crpag(ALOS_PATH, OUT_ALOS, 'ALOS')
else:
    print(f'\nALOS file not found ({ALOS_PATH})')
    print('Upload tile503_ALOS.tif from Mac to Drive/IITJ/ and re-run Cell 11')

# ── 7. Summary ────────────────────────────────────────────────────────────────
print('\n' + '═'*60)
print('OUTPUTS')
print('═'*60)
for label, path in [('CRPAG + Copernicus', OUT_COP), ('CRPAG + ALOS', OUT_ALOS)]:
    if os.path.exists(path):
        with rasterio.open(path) as s:
            arr = s.read(1).astype(float)
            arr[(arr<-500)|(arr>9000)] = np.nan
        print(f'  {label:28s}: {s.height}×{s.width}  '
              f'range={np.nanmin(arr):.0f}–{np.nanmax(arr):.0f}m  '
              f'nan={np.isnan(arr).mean():.1%}  '
              f'{os.path.getsize(path)/1e6:.0f}MB')
    else:
        print(f'  {label:28s}: NOT CREATED')
