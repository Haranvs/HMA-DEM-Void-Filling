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
from tensorflow.keras.layers import Add, Conv2D, Input
from tensorflow.keras.models import Model


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "validation_outputs"
ORIGINAL_8M = ROOT / "8m_HMA_DEM_ext_2.tif"
CRPAG_FILLED = OUT / "Filled_DEM_CRPAG_updated.tif"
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


def block_holdout(valid, block=96, fraction=0.18, seed=41):
    rng = np.random.default_rng(seed)
    h, w = valid.shape
    holdout = np.zeros_like(valid, dtype=bool)
    for r in range(0, h - block + 1, block):
        for c in range(0, w - block + 1, block):
            patch = valid[r : r + block, c : c + block]
            if patch.mean() > 0.95 and rng.random() < fraction:
                holdout[r : r + block, c : c + block] = True
    # Keep a small buffer out of training so validation is not just boundary copying.
    buffer = binary_dilation(holdout, iterations=6)
    train_valid = valid & ~buffer
    return holdout, train_valid


def build_model():
    x0 = Input(shape=(128, 128, 3))
    x = Conv2D(24, 3, padding="same", activation="relu")(x0)
    for _ in range(4):
        y = Conv2D(24, 3, padding="same", activation="relu")(x)
        y = Conv2D(24, 3, padding="same")(y)
        x = Add()([x, y])
    out = Conv2D(1, 3, padding="same")(x)
    return Model(x0, out)


def main():
    tf.keras.utils.set_random_seed(41)
    rng = np.random.default_rng(41)

    original, profile, nodata = read(ORIGINAL_8M)
    crpag, _, _ = read(CRPAG_FILLED)
    cubic, _, _ = read(CUBIC_8M)
    lanczos, _, _ = read(LANCZOS_8M)

    original_valid = valid_mask(original, nodata)
    holdout, train_valid = block_holdout(original_valid)

    # Construct a train target: original where allowed, CRPAG elsewhere.
    target = np.where(train_valid, original, crpag).astype("float32")
    target_valid = np.isfinite(target)

    # Also create a pure classical fill of the withheld holes for comparison.
    withheld_input = np.where(train_valid, original, nodata).astype("float32")
    classical_fill = fillnodata(withheld_input, mask=train_valid.astype("uint8"), max_search_distance=512)
    still_bad = ~np.isfinite(classical_fill) | (classical_fill == nodata)
    if still_bad.any():
        indices = distance_transform_edt(~(~still_bad), return_distances=False, return_indices=True)
        classical_fill[still_bad] = classical_fill[indices[0][still_bad], indices[1][still_bad]]

    distance_to_train = distance_transform_edt(~train_valid).astype("float32")
    weak_conf = 0.03 + 0.22 * np.exp(-distance_to_train / 96.0)
    weights = np.where(train_valid, 1.0, weak_conf).astype("float32")
    weights[holdout] = 0.0
    weights[~target_valid] = 0.0

    scaler = MinMaxScaler().fit(target[target_valid].reshape(-1, 1))
    cubicn = scaler.transform(cubic.reshape(-1, 1)).reshape(cubic.shape).astype("float32")
    targetn = scaler.transform(target.reshape(-1, 1)).reshape(target.shape).astype("float32")
    cubicn = np.clip(cubicn, 0, 1)
    targetn = np.clip(targetn, 0, 1)

    gy, gx = np.gradient(cubicn)
    x_full = np.stack([cubicn, gx.astype("float32"), gy.astype("float32")], axis=-1)
    y_full = (targetn - cubicn)[..., None].astype("float32")

    coords = []
    for _ in range(380):
        r = int(rng.integers(0, original.shape[0] - 128))
        c = int(rng.integers(0, original.shape[1] - 128))
        wp = weights[r : r + 128, c : c + 128]
        if wp.mean() > 0.25 and not holdout[r : r + 128, c : c + 128].any():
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
        epochs=8,
        batch_size=8,
        verbose=2,
    )

    h, w = original.shape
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

    predn = np.clip(cubicn + residual / np.maximum(count, 1), 0, 1)
    pred = scaler.inverse_transform(predn.reshape(-1, 1)).reshape(original.shape).astype("float32")

    out_path = OUT / "withheld_valid_weighted_cnn_8m.tif"
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(pred, 1)

    mask_eval = holdout & original_valid
    report = {
        "holdout_pixels": int(mask_eval.sum()),
        "training_pixels_after_buffer": int(train_valid.sum()),
        "validation_on_hidden_original_8m_pixels": {
            "cubic": metrics(cubic, original, mask_eval),
            "lanczos": metrics(lanczos, original, mask_eval),
            "crpag_target": metrics(crpag, original, mask_eval),
            "classical_fillnodata_from_masked_original": metrics(classical_fill, original, mask_eval),
            "weighted_cnn": metrics(pred, original, mask_eval),
        },
        "training_final": {k: float(v[-1]) for k, v in hist.history.items()},
        "output": str(out_path),
    }
    report_path = OUT / "withheld_valid_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
