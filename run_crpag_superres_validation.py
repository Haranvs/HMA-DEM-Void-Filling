import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import rasterio
from affine import Affine
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Conv2D,
    Conv2DTranspose,
    Input,
    LeakyReLU,
    Multiply,
    concatenate,
)
from tensorflow.keras.models import Model


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "validation_outputs"
OUT.mkdir(exist_ok=True)

VOID_DEM = ROOT / "8m_HMA_DEM_ext_2.tif"
REFERENCE_DEM = ROOT / "Void_Filled_2.tif"
SENTINEL = ROOT / "Sentinel_Ext_2.tif"


def valid_mask(a, nodata):
    mask = np.isfinite(a)
    if nodata is not None:
        mask &= a != nodata
    return mask


def fill_remaining_nodata(a, nodata):
    filled = a.astype("float32").copy()
    valid = valid_mask(filled, nodata)
    for dist in (64, 192, 512, 2048):
        if valid.all():
            break
        filled = fillnodata(filled, mask=valid.astype("uint8"), max_search_distance=float(dist))
        valid = valid_mask(filled, nodata)
    if not valid.all():
        indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        filled[~valid] = filled[indices[0][~valid], indices[1][~valid]]
    return filled


def normalize_with_scaler(a, mask=None):
    if mask is None:
        mask = np.isfinite(a)
    scaler = MinMaxScaler()
    scaler.fit(a[mask].reshape(-1, 1))
    out = np.zeros(a.shape, dtype="float32")
    out[mask] = scaler.transform(a[mask].reshape(-1, 1)).ravel()
    return out, scaler


def denorm(a, scaler):
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape).astype("float32")


def augment_triplet(a, b, c, rng):
    if rng.random() < 0.5:
        a, b, c = np.flip(a, 1), np.flip(b, 1), np.flip(c, 1)
    if rng.random() < 0.5:
        a, b, c = np.flip(a, 0), np.flip(b, 0), np.flip(c, 0)
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        a, b, c = np.rot90(a, k), np.rot90(b, k), np.rot90(c, k)
    return a.copy(), b.copy(), c.copy()


def make_patches(dem, aux, target, patch_size=256, stride=128, augment=True, seed=42):
    rng = np.random.default_rng(seed)
    xs, ws, ys = [], [], []
    h, w = dem.shape
    for row in range(0, h - patch_size + 1, stride):
        for col in range(0, w - patch_size + 1, stride):
            a = dem[row : row + patch_size, col : col + patch_size]
            b = aux[row : row + patch_size, col : col + patch_size]
            c = target[row : row + patch_size, col : col + patch_size]
            if augment:
                a, b, c = augment_triplet(a, b, c, rng)
            xs.append(a)
            ws.append(b)
            ys.append(c)
    return (
        np.expand_dims(np.stack(xs), -1).astype("float32"),
        np.expand_dims(np.stack(ws), -1).astype("float32"),
        np.expand_dims(np.stack(ys), -1).astype("float32"),
    )


class ICAM(tf.keras.layers.Layer):
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = int(input_shape[0][-1])
        self.channel_align = Conv2D(channels, 1, padding="same")
        self.shared_mlp = tf.keras.Sequential(
            [Conv2D(max(channels // self.ratio, 1), 1, activation="relu"), Conv2D(channels, 1, activation="sigmoid")]
        )

    def call(self, inputs):
        dem_feat, img_feat = inputs
        if dem_feat.shape[-1] != img_feat.shape[-1]:
            img_feat = self.channel_align(img_feat)
        combined = Add()([dem_feat, img_feat])
        weights = self.shared_mlp(tf.reduce_mean(combined, axis=[1, 2], keepdims=True))
        return Multiply()([dem_feat, weights])


class TFG_RPAB(tf.keras.layers.Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = Conv2D(filters, 3, padding="same")
        self.conv2 = Conv2D(filters, 3, padding="same")
        self.pyramid_convs = [Conv2D(filters, 3, padding="same") for _ in range(3)]
        self.attention = Conv2D(filters, 1, activation="sigmoid")

    def call(self, x):
        x = LeakyReLU(0.2)(self.conv1(x))
        x = self.conv2(x)
        pyramid = Add()([conv(x) for conv in self.pyramid_convs])
        return Multiply()([x, self.attention(pyramid)])


def build_crpag():
    dem_input = Input(shape=(256, 256, 1))
    sentinel_input = Input(shape=(256, 256, 1))
    x = Conv2D(32, 4, strides=2, padding="same")(dem_input)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(64, 4, strides=2, padding="same")(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.2)(x)
    y = Conv2D(32, 4, strides=2, padding="same")(sentinel_input)
    y = LeakyReLU(0.2)(y)
    y = Conv2D(64, 4, strides=2, padding="same")(y)
    y = BatchNormalization()(y)
    y = LeakyReLU(0.2)(y)
    fused = concatenate([x, y])
    fused = ICAM()([fused, y])
    fused = TFG_RPAB(64)(fused)
    fused = TFG_RPAB(64)(fused)
    x = Conv2DTranspose(32, 4, strides=2, padding="same")(fused)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.2)(x)
    out = Conv2DTranspose(1, 4, strides=2, padding="same", activation="sigmoid")(x)
    return Model([dem_input, sentinel_input], out)


def tiled_predict(model, dem, aux, tile_size=256, overlap=64):
    h, w = dem.shape
    out = np.zeros((h, w), dtype="float32")
    cnt = np.zeros((h, w), dtype="float32")
    step = tile_size - overlap
    for row in range(0, h, step):
        for col in range(0, w, step):
            r2, c2 = min(row + tile_size, h), min(col + tile_size, w)
            dt = dem[row:r2, col:c2]
            at = aux[row:r2, col:c2]
            py, px = tile_size - dt.shape[0], tile_size - dt.shape[1]
            dt = np.pad(dt, ((0, py), (0, px)), mode="reflect")
            at = np.pad(at, ((0, py), (0, px)), mode="reflect")
            pred = model.predict([dt[None, ..., None], at[None, ..., None]], verbose=0)[0, ..., 0]
            out[row:r2, col:c2] += pred[: r2 - row, : c2 - col]
            cnt[row:r2, col:c2] += 1
    return out / np.maximum(cnt, 1)


def metrics(pred, truth, mask):
    d = pred[mask] - truth[mask]
    return {
        "mae_m": float(np.mean(np.abs(d))),
        "rmse_m": float(np.sqrt(np.mean(d * d))),
        "bias_m": float(np.mean(d)),
        "p95_abs_m": float(np.percentile(np.abs(d), 95)),
        "r2": float(r2_score(truth[mask], pred[mask])),
        "pixels": int(mask.sum()),
    }


def save_tif(path, array, profile, nodata):
    p = profile.copy()
    p.update(dtype="float32", count=1, nodata=nodata)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(array.astype("float32"), 1)


def build_superres_residual_cnn(channels=3):
    inp = Input(shape=(256, 256, channels))
    x = Conv2D(48, 3, padding="same", activation="relu")(inp)
    skip = x
    for _ in range(6):
        y = Conv2D(48, 3, padding="same", activation="relu")(x)
        y = Conv2D(48, 3, padding="same")(y)
        x = Add()([x, y])
    x = Add()([x, skip])
    out = Conv2D(1, 3, padding="same")(x)
    return Model(inp, out)


def downscale_to_30_then_up(hr, profile, nodata, method):
    transform8, crs = profile["transform"], profile["crs"]
    bounds = rasterio.transform.array_bounds(hr.shape[0], hr.shape[1], transform8)
    left, bottom, right, top = bounds
    w30 = int(np.ceil((right - left) / 30.0))
    h30 = int(np.ceil((top - bottom) / 30.0))
    transform30 = Affine(30.0, 0, left, 0, -30.0, top)
    lr30 = np.full((h30, w30), nodata, dtype="float32")
    reproject(
        hr,
        lr30,
        src_transform=transform8,
        src_crs=crs,
        dst_transform=transform30,
        dst_crs=crs,
        src_nodata=nodata,
        dst_nodata=nodata,
        resampling=Resampling.average,
    )
    up = np.full(hr.shape, nodata, dtype="float32")
    reproject(
        lr30,
        up,
        src_transform=transform30,
        src_crs=crs,
        dst_transform=transform8,
        dst_crs=crs,
        src_nodata=nodata,
        dst_nodata=nodata,
        resampling=method,
    )
    return lr30, transform30, up


def main():
    np.random.seed(7)
    tf.keras.utils.set_random_seed(7)

    with rasterio.open(VOID_DEM) as src:
        small = src.read(1).astype("float32")
        profile = src.profile.copy()
        nodata = src.nodata
    with rasterio.open(REFERENCE_DEM) as src:
        reference_raw = src.read(1).astype("float32")
    with rasterio.open(SENTINEL) as src:
        sentinel = src.read(1).astype("float32")

    small_valid = valid_mask(small, nodata)
    small_void = ~small_valid
    reference = fill_remaining_nodata(reference_raw, nodata)
    ref_valid = np.isfinite(reference)

    save_tif(OUT / "reference_8m_repaired_for_training.tif", reference, profile, nodata)

    small_input = np.where(small_valid, small, 0.0)
    small_norm, small_scaler = normalize_with_scaler(small_input, small_valid)
    ref_norm = small_scaler.transform(reference.reshape(-1, 1)).reshape(reference.shape).astype("float32")
    ref_norm = np.clip(ref_norm, 0, 1)
    sentinel_norm, _ = normalize_with_scaler(sentinel, np.isfinite(sentinel) & (sentinel != 0))

    x_dem, x_sen, y = make_patches(small_norm, sentinel_norm, ref_norm, patch_size=256, stride=128, augment=True)
    crpag = build_crpag()
    crpag.compile(optimizer=tf.keras.optimizers.Adam(2e-4, clipvalue=1.0), loss="mae", metrics=["mse"])
    hist = crpag.fit([x_dem, x_sen], y, batch_size=8, epochs=25, validation_split=0.2, verbose=2)

    filled_norm_pred = tiled_predict(crpag, small_norm, sentinel_norm)
    filled_norm = np.where(small_void, filled_norm_pred, small_norm)
    filled = denorm(np.clip(filled_norm, 0, 1), small_scaler)
    save_tif(OUT / "Filled_DEM_CRPAG_updated.tif", filled, profile, nodata)

    crpag_holdout = metrics(filled, reference, small_void & ref_valid)
    crpag_known = metrics(filled, reference, small_valid & ref_valid)

    # DEM_SuperRes-style validation: degrade filled HR to 30m, upscale, then train a residual CNN.
    lr30, transform30, up_cubic = downscale_to_30_then_up(filled, profile, nodata, Resampling.cubic)
    _, _, up_lanczos = downscale_to_30_then_up(filled, profile, nodata, Resampling.lanczos)
    profile30 = profile.copy()
    profile30.update(height=lr30.shape[0], width=lr30.shape[1], transform=transform30)
    save_tif(OUT / "synthetic_30m_from_crpag_filled.tif", lr30, profile30, nodata)
    save_tif(OUT / "superres_baseline_cubic_8m.tif", up_cubic, profile, nodata)
    save_tif(OUT / "superres_baseline_lanczos_8m.tif", up_lanczos, profile, nodata)

    sr_mask = valid_mask(up_cubic, nodata) & valid_mask(filled, nodata)
    up_norm = small_scaler.transform(up_cubic.reshape(-1, 1)).reshape(up_cubic.shape).astype("float32")
    up_norm = np.clip(up_norm, 0, 1)
    slope_y, slope_x = np.gradient(up_norm)
    sr_input = np.stack([up_norm, slope_x.astype("float32"), slope_y.astype("float32")], axis=-1)
    sr_target = (ref_norm - up_norm)[..., None].astype("float32")

    xs, ys = [], []
    for row in range(0, sr_input.shape[0] - 255, 128):
        for col in range(0, sr_input.shape[1] - 255, 128):
            patch_mask = sr_mask[row : row + 256, col : col + 256]
            if patch_mask.mean() > 0.95:
                xs.append(sr_input[row : row + 256, col : col + 256])
                ys.append(sr_target[row : row + 256, col : col + 256])
    xs = np.stack(xs).astype("float32")
    ys = np.stack(ys).astype("float32")
    split = max(1, int(len(xs) * 0.8))

    sr = build_superres_residual_cnn(channels=3)
    sr.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="mae", metrics=["mse"])
    sr_hist = sr.fit(xs[:split], ys[:split], validation_data=(xs[split:], ys[split:]), batch_size=8, epochs=30, verbose=2)

    # Tiled prediction for the 3-channel super-resolution model.
    h, w = up_norm.shape
    out = np.zeros((h, w), dtype="float32")
    cnt = np.zeros((h, w), dtype="float32")
    for row in range(0, h, 192):
        for col in range(0, w, 192):
            r2, c2 = min(row + 256, h), min(col + 256, w)
            tile = sr_input[row:r2, col:c2]
            py, px = 256 - tile.shape[0], 256 - tile.shape[1]
            tile = np.pad(tile, ((0, py), (0, px), (0, 0)), mode="reflect")
            pred = sr.predict(tile[None], verbose=0)[0, ..., 0]
            out[row:r2, col:c2] += pred[: r2 - row, : c2 - col]
            cnt[row:r2, col:c2] += 1
    residual_pred = out / np.maximum(cnt, 1)
    sr_norm = np.clip(up_norm + residual_pred, 0, 1)
    sr_dem = denorm(sr_norm, small_scaler)
    save_tif(OUT / "superres_residual_cnn_8m.tif", sr_dem, profile, nodata)

    report = {
        "input_void_dem": str(VOID_DEM),
        "reference_repaired": str(OUT / "reference_8m_repaired_for_training.tif"),
        "filled_crpag": str(OUT / "Filled_DEM_CRPAG_updated.tif"),
        "superres_residual_cnn": str(OUT / "superres_residual_cnn_8m.tif"),
        "void_pixels_in_original_8m": int(small_void.sum()),
        "crpag_training_final": {k: float(v[-1]) for k, v in hist.history.items()},
        "crpag_validation_on_original_void_area_vs_repaired_reference": crpag_holdout,
        "crpag_validation_on_known_area_vs_repaired_reference": crpag_known,
        "superres_baseline_cubic_vs_crpag_filled": metrics(up_cubic, filled, sr_mask),
        "superres_baseline_lanczos_vs_crpag_filled": metrics(up_lanczos, filled, sr_mask),
        "superres_residual_cnn_vs_crpag_filled": metrics(sr_dem, filled, sr_mask),
        "superres_training_final": {k: float(v[-1]) for k, v in sr_hist.history.items()},
        "notes": [
            "Void_Filled_2.tif still had nodata, so it was repaired with rasterio.fillnodata plus nearest fallback before training.",
            "CRPAG notebook validation on blended known pixels is not meaningful by itself; this report also scores original void areas against repaired reference.",
            "DEM_SuperRes.ipynb PyTorch dependencies were unavailable, so its residual-learning idea was run as a local TensorFlow residual CNN.",
        ],
    }
    with open(OUT / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
