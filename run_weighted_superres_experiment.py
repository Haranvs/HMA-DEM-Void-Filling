import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import rasterio
import tensorflow as tf
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Add, Conv2D, Input
from tensorflow.keras.models import Model


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "validation_outputs"
MIXED_TARGET = OUT / "Filled_DEM_CRPAG_updated.tif"
ORIGINAL_8M = ROOT / "8m_HMA_DEM_ext_2.tif"
CUBIC_8M = OUT / "superres_baseline_cubic_8m.tif"
LANCZOS_8M = OUT / "superres_baseline_lanczos_8m.tif"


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


def build_model():
    x0 = Input(shape=(128, 128, 3))
    x = Conv2D(16, 3, padding="same", activation="relu")(x0)
    for _ in range(3):
        y = Conv2D(16, 3, padding="same", activation="relu")(x)
        y = Conv2D(16, 3, padding="same")(y)
        x = Add()([x, y])
    out = Conv2D(1, 3, padding="same")(x)
    return Model(x0, out)


def main():
    tf.keras.utils.set_random_seed(23)
    rng = np.random.default_rng(23)

    target, profile, nodata = read(MIXED_TARGET)
    original, _, original_nodata = read(ORIGINAL_8M)
    cubic, _, _ = read(CUBIC_8M)
    lanczos, _, _ = read(LANCZOS_8M)

    original_valid = valid_mask(original, original_nodata)
    original_void = ~original_valid
    target_valid = valid_mask(target, nodata)

    # Confidence map: original pixels are trusted; CRPAG-filled pixels are weak
    # supervision, with slightly higher confidence near real DEM boundaries.
    distance_to_valid = distance_transform_edt(original_void).astype("float32")
    weak_conf = 0.05 + 0.25 * np.exp(-distance_to_valid / 96.0)
    weights = np.where(original_valid, 1.0, weak_conf).astype("float32")
    weights[~target_valid] = 0.0

    scaler = MinMaxScaler().fit(target[target_valid].reshape(-1, 1))
    target_norm = scaler.transform(target.reshape(-1, 1)).reshape(target.shape).astype("float32")
    cubic_norm = scaler.transform(cubic.reshape(-1, 1)).reshape(cubic.shape).astype("float32")
    target_norm = np.clip(target_norm, 0, 1)
    cubic_norm = np.clip(cubic_norm, 0, 1)

    gy, gx = np.gradient(cubic_norm)
    x_full = np.stack([cubic_norm, gx.astype("float32"), gy.astype("float32")], axis=-1)
    y_full = (target_norm - cubic_norm)[..., None].astype("float32")

    coords = []
    for _ in range(260):
        r = int(rng.integers(0, target.shape[0] - 128))
        c = int(rng.integers(0, target.shape[1] - 128))
        if weights[r : r + 128, c : c + 128].mean() > 0.2:
            coords.append((r, c))
    xs = np.stack([x_full[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")
    ys = np.stack([y_full[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")
    ws = np.stack([weights[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")

    split = int(len(xs) * 0.8)
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="mae", weighted_metrics=["mse"])
    hist = model.fit(
        xs[:split],
        ys[:split],
        sample_weight=ws[:split],
        validation_data=(xs[split:], ys[split:], ws[split:]),
        epochs=5,
        batch_size=8,
        verbose=2,
    )

    h, w = target.shape
    residual = np.zeros((h, w), dtype="float32")
    count = np.zeros((h, w), dtype="float32")
    for r in range(0, h, 96):
        for c in range(0, w, 96):
            r2, c2 = min(r + 128, h), min(c + 128, w)
            tile = x_full[r:r2, c:c2]
            py, px = 128 - tile.shape[0], 128 - tile.shape[1]
            tile = np.pad(tile, ((0, py), (0, px), (0, 0)), mode="reflect")
            pred = model.predict(tile[None], verbose=0)[0, ..., 0]
            residual[r:r2, c:c2] += pred[: r2 - r, : c2 - c]
            count[r:r2, c:c2] += 1

    pred_norm = np.clip(cubic_norm + residual / np.maximum(count, 1), 0, 1)
    pred = scaler.inverse_transform(pred_norm.reshape(-1, 1)).reshape(target.shape).astype("float32")

    out_path = OUT / "superres_weighted_confidence_cnn_8m.tif"
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(pred, 1)

    trusted_mask = original_valid & target_valid
    weak_mask = original_void & target_valid
    all_mask = target_valid

    report = {
        "confidence_weights": {
            "original_valid_weight": 1.0,
            "filled_void_weight_min": float(weights[weak_mask].min()),
            "filled_void_weight_max": float(weights[weak_mask].max()),
            "filled_void_weight_mean": float(weights[weak_mask].mean()),
        },
        "against_mixed_target_all_pixels": {
            "cubic": metrics(cubic, target, all_mask),
            "lanczos": metrics(lanczos, target, all_mask),
            "weighted_cnn": metrics(pred, target, all_mask),
        },
        "against_original_valid_pixels_only": {
            "cubic": metrics(cubic, original, trusted_mask),
            "lanczos": metrics(lanczos, original, trusted_mask),
            "weighted_cnn": metrics(pred, original, trusted_mask),
        },
        "against_crpag_filled_void_pixels_only": {
            "cubic": metrics(cubic, target, weak_mask),
            "lanczos": metrics(lanczos, target, weak_mask),
            "weighted_cnn": metrics(pred, target, weak_mask),
        },
        "training_final": {k: float(v[-1]) for k, v in hist.history.items()},
        "output": str(out_path),
    }
    report_path = OUT / "weighted_superres_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
