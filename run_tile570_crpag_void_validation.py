import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import rasterio
from rasterio.fill import fillnodata
from scipy.ndimage import binary_dilation, distance_transform_edt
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
OUT = ROOT / "tile570_outputs"
DEM_CLIP = OUT / "tile570_8m_clip_original.tif"
REFERENCE = OUT / "tile570_8m_reference_filled.tif"
SENTINEL = OUT / "tile570_sentinel_b4_aligned.tif"
SIZE = 2048


def read(path):
    with rasterio.open(path) as src:
        return src.read(1).astype("float32"), src.profile.copy(), src.nodata


def valid_mask(a, nodata):
    m = np.isfinite(a)
    if nodata is not None:
        m &= a != nodata
    return m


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


def block_holdout(valid, block=96, fraction=0.18, seed=73):
    rng = np.random.default_rng(seed)
    holdout = np.zeros_like(valid, dtype=bool)
    h, w = valid.shape
    for r in range(0, h - block + 1, block):
        for c in range(0, w - block + 1, block):
            patch = valid[r : r + block, c : c + block]
            if patch.mean() > 0.98 and rng.random() < fraction:
                holdout[r : r + block, c : c + block] = True
    train_valid = valid & ~binary_dilation(holdout, iterations=8)
    return holdout, train_valid


class ICAM(tf.keras.layers.Layer):
    def __init__(self, ratio=8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = int(input_shape[0][-1])
        self.channel_align = Conv2D(channels, 1, padding="same")
        self.shared_mlp = tf.keras.Sequential(
            [
                Conv2D(max(channels // self.ratio, 1), 1, activation="relu"),
                Conv2D(channels, 1, activation="sigmoid"),
            ]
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
    dem_input = Input(shape=(128, 128, 1))
    sentinel_input = Input(shape=(128, 128, 1))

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


def make_patches(dem_in, sentinel, target, weights, holdout, seed=73):
    rng = np.random.default_rng(seed)
    coords = []
    for _ in range(520):
        r = int(rng.integers(0, SIZE - 128))
        c = int(rng.integers(0, SIZE - 128))
        wp = weights[r : r + 128, c : c + 128]
        if wp.mean() > 0.35 and not holdout[r : r + 128, c : c + 128].any():
            coords.append((r, c))
    x_dem = np.stack([dem_in[r : r + 128, c : c + 128] for r, c in coords])[..., None]
    x_sen = np.stack([sentinel[r : r + 128, c : c + 128] for r, c in coords])[..., None]
    y = np.stack([target[r : r + 128, c : c + 128] for r, c in coords])[..., None]
    w = np.stack([weights[r : r + 128, c : c + 128] for r, c in coords])
    return x_dem.astype("float32"), x_sen.astype("float32"), y.astype("float32"), w.astype("float32")


def tiled_predict(model, dem_in, sentinel):
    out = np.zeros((SIZE, SIZE), dtype="float32")
    count = np.zeros((SIZE, SIZE), dtype="float32")
    for r in range(0, SIZE, 96):
        for c in range(0, SIZE, 96):
            r2, c2 = min(r + 128, SIZE), min(c + 128, SIZE)
            d = dem_in[r:r2, c:c2]
            s = sentinel[r:r2, c:c2]
            py, px = 128 - d.shape[0], 128 - d.shape[1]
            d = np.pad(d, ((0, py), (0, px)), mode="reflect")
            s = np.pad(s, ((0, py), (0, px)), mode="reflect")
            pred = model.predict([d[None, ..., None], s[None, ..., None]], verbose=0)[0, ..., 0]
            out[r:r2, c:c2] += pred[: r2 - r, : c2 - c]
            count[r:r2, c:c2] += 1
    return out / np.maximum(count, 1)


def main():
    tf.keras.utils.set_random_seed(73)

    dem, profile, nodata = read(DEM_CLIP)
    reference, _, _ = read(REFERENCE)
    sentinel, _, _ = read(SENTINEL)

    original_valid = valid_mask(dem, nodata)
    holdout, train_valid = block_holdout(original_valid)
    real_void = ~original_valid
    eval_mask = holdout & original_valid

    # Input to CRPAG: known training DEM values remain, hidden pixels and real voids are blank.
    masked_input = np.where(train_valid, dem, 0.0).astype("float32")

    # Target: original DEM where trusted, repaired reference in real voids.
    target = np.where(original_valid, dem, reference).astype("float32")

    weights = np.zeros_like(dem, dtype="float32")
    weights[train_valid] = 1.0
    dist_to_train = distance_transform_edt(~train_valid).astype("float32")
    weights[real_void] = 0.03 + 0.17 * np.exp(-dist_to_train[real_void] / 96.0)
    weights[holdout] = 0.0

    scaler = MinMaxScaler().fit(reference.reshape(-1, 1))
    dem_norm = np.zeros_like(dem, dtype="float32")
    dem_norm[train_valid] = scaler.transform(dem[train_valid].reshape(-1, 1)).ravel()
    target_norm = scaler.transform(target.reshape(-1, 1)).reshape(target.shape).astype("float32")
    target_norm = np.clip(target_norm, 0, 1)

    sentinel_mask = np.isfinite(sentinel) & (sentinel != 0)
    sentinel_norm = np.zeros_like(sentinel, dtype="float32")
    s_scaler = MinMaxScaler().fit(sentinel[sentinel_mask].reshape(-1, 1))
    sentinel_norm[sentinel_mask] = s_scaler.transform(sentinel[sentinel_mask].reshape(-1, 1)).ravel()

    x_dem, x_sen, y, w = make_patches(dem_norm, sentinel_norm, target_norm, weights, holdout)
    split = int(len(x_dem) * 0.8)

    model = build_crpag()
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-4, clipvalue=1.0), loss="mae", weighted_metrics=["mse"])
    hist = model.fit(
        [x_dem[:split], x_sen[:split]],
        y[:split],
        sample_weight=w[:split],
        validation_data=([x_dem[split:], x_sen[split:]], y[split:], w[split:]),
        epochs=10,
        batch_size=8,
        verbose=2,
    )

    pred_norm = tiled_predict(model, dem_norm, sentinel_norm)
    pred = scaler.inverse_transform(np.clip(pred_norm, 0, 1).reshape(-1, 1)).reshape(dem.shape).astype("float32")

    # Final filled product copies known DEM and uses CRPAG only where hidden/void.
    crpag_filled_masked = np.where(train_valid, dem, pred).astype("float32")
    out_path = OUT / "tile570_crpag_masked_validation_fill.tif"
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(crpag_filled_masked, 1)

    masked_for_fillnodata = np.where(train_valid, dem, nodata).astype("float32")
    fill_512 = fillnodata(masked_for_fillnodata, mask=train_valid.astype("uint8"), max_search_distance=512)
    fill_2048 = fillnodata(masked_for_fillnodata, mask=train_valid.astype("uint8"), max_search_distance=2048)

    report = {
        "holdout_pixels": int(eval_mask.sum()),
        "train_valid_pixels": int(train_valid.sum()),
        "real_void_pixels_in_clip": int(real_void.sum()),
        "validation_on_hidden_original_8m_pixels": {
            "fillnodata_512": metrics(fill_512, dem, eval_mask),
            "fillnodata_2048": metrics(fill_2048, dem, eval_mask),
            "crpag_style_model": metrics(pred, dem, eval_mask),
            "crpag_final_blended": metrics(crpag_filled_masked, dem, eval_mask),
        },
        "training_final": {k: float(v[-1]) for k, v in hist.history.items()},
        "outputs": {
            "filled_masked_validation": str(out_path),
            "report": str(OUT / "tile570_crpag_void_validation_report.json"),
        },
        "interpretation_guardrail": "Metrics are computed only on real original DEM pixels that were hidden before training.",
    }
    report_path = OUT / "tile570_crpag_void_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
