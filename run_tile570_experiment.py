import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import rasterio
from affine import Affine
from rasterio.fill import fillnodata
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import binary_dilation, distance_transform_edt
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.layers import Add, Conv2D, Input
from tensorflow.keras.models import Model


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tile570_outputs"
OUT.mkdir(exist_ok=True)

DEM = ROOT / "HMA_DEM8m_MOS_20170716_tile-570.tif"
SENTINEL = ROOT / "Sentinel_B4.tif"
ROW = 8704
COL = 5120
SIZE = 2048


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


def save_tif(path, arr, profile, nodata=None):
    p = profile.copy()
    p.update(dtype="float32", count=1)
    if nodata is not None:
        p.update(nodata=nodata)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype("float32"), 1)


def fill_reference(dem, valid, nodata):
    filled = dem.copy()
    for dist in (64, 192, 512, 2048):
        valid_now = valid_mask(filled, nodata)
        if valid_now.all():
            break
        filled = fillnodata(filled, mask=valid_now.astype("uint8"), max_search_distance=float(dist))
    valid_now = valid_mask(filled, nodata)
    if not valid_now.all():
        idx = distance_transform_edt(~valid_now, return_distances=False, return_indices=True)
        filled[~valid_now] = filled[idx[0][~valid_now], idx[1][~valid_now]]
    return filled


def downsample_up(hr, profile, nodata, method):
    transform8, crs = profile["transform"], profile["crs"]
    left, bottom, right, top = rasterio.transform.array_bounds(hr.shape[0], hr.shape[1], transform8)
    w30 = int(np.ceil((right - left) / 30.0))
    h30 = int(np.ceil((top - bottom) / 30.0))
    transform30 = Affine(30.0, 0, left, 0, -30.0, top)
    lr = np.full((h30, w30), nodata, dtype="float32")
    reproject(
        hr,
        lr,
        src_transform=transform8,
        src_crs=crs,
        dst_transform=transform30,
        dst_crs=crs,
        src_nodata=nodata,
        dst_nodata=nodata,
        resampling=Resampling.average,
    )
    up = np.full_like(hr, nodata, dtype="float32")
    reproject(
        lr,
        up,
        src_transform=transform30,
        src_crs=crs,
        dst_transform=transform8,
        dst_crs=crs,
        src_nodata=nodata,
        dst_nodata=nodata,
        resampling=method,
    )
    return lr, transform30, up


def block_holdout(valid, block=96, fraction=0.18, seed=57):
    rng = np.random.default_rng(seed)
    holdout = np.zeros_like(valid, dtype=bool)
    h, w = valid.shape
    for r in range(0, h - block + 1, block):
        for c in range(0, w - block + 1, block):
            patch = valid[r : r + block, c : c + block]
            if patch.mean() > 0.98 and rng.random() < fraction:
                holdout[r : r + block, c : c + block] = True
    train = valid & ~binary_dilation(holdout, iterations=6)
    return holdout, train


def build_model(channels=4):
    inp = Input(shape=(128, 128, channels))
    x = Conv2D(24, 3, padding="same", activation="relu")(inp)
    for _ in range(4):
        y = Conv2D(24, 3, padding="same", activation="relu")(x)
        y = Conv2D(24, 3, padding="same")(y)
        x = Add()([x, y])
    out = Conv2D(1, 3, padding="same")(x)
    return Model(inp, out)


def main():
    tf.keras.utils.set_random_seed(57)
    rng = np.random.default_rng(57)

    with rasterio.open(DEM) as src:
        win = Window(COL, ROW, SIZE, SIZE)
        dem = src.read(1, window=win).astype("float32")
        profile = src.profile.copy()
        profile.update(height=SIZE, width=SIZE, transform=rasterio.windows.transform(win, src.transform))
        nodata = src.nodata
        crs = src.crs
        transform = profile["transform"]

    valid = valid_mask(dem, nodata)
    save_tif(OUT / "tile570_8m_clip_original.tif", dem, profile, nodata)

    sentinel = np.zeros_like(dem, dtype="float32")
    with rasterio.open(SENTINEL) as src:
        reproject(
            rasterio.band(src, 1),
            sentinel,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.cubic,
        )
    save_tif(OUT / "tile570_sentinel_b4_aligned.tif", sentinel, profile, 0.0)

    reference = fill_reference(dem, valid, nodata)
    save_tif(OUT / "tile570_8m_reference_filled.tif", reference, profile, nodata)

    lr30, transform30, cubic = downsample_up(reference, profile, nodata, Resampling.cubic)
    _, _, lanczos = downsample_up(reference, profile, nodata, Resampling.lanczos)
    p30 = profile.copy()
    p30.update(height=lr30.shape[0], width=lr30.shape[1], transform=transform30)
    save_tif(OUT / "tile570_synthetic_30m.tif", lr30, p30, nodata)
    save_tif(OUT / "tile570_up_cubic_8m.tif", cubic, profile, nodata)
    save_tif(OUT / "tile570_up_lanczos_8m.tif", lanczos, profile, nodata)

    holdout, train_valid = block_holdout(valid)
    eval_mask = holdout & valid

    target = np.where(train_valid, dem, reference).astype("float32")
    target_valid = np.isfinite(target) & (target != nodata)
    dist = distance_transform_edt(~train_valid).astype("float32")
    weights = np.where(train_valid, 1.0, 0.03 + 0.22 * np.exp(-dist / 96.0)).astype("float32")
    weights[holdout] = 0.0
    weights[~target_valid] = 0.0

    scaler = MinMaxScaler().fit(reference.reshape(-1, 1))
    cubicn = scaler.transform(cubic.reshape(-1, 1)).reshape(cubic.shape).astype("float32")
    targetn = scaler.transform(target.reshape(-1, 1)).reshape(target.shape).astype("float32")
    sentinel_mask = np.isfinite(sentinel) & (sentinel != 0)
    sentineln = np.zeros_like(sentinel, dtype="float32")
    if sentinel_mask.any():
        s_scaler = MinMaxScaler().fit(sentinel[sentinel_mask].reshape(-1, 1))
        sentineln[sentinel_mask] = s_scaler.transform(sentinel[sentinel_mask].reshape(-1, 1)).ravel()
    cubicn = np.clip(cubicn, 0, 1)
    targetn = np.clip(targetn, 0, 1)
    gy, gx = np.gradient(cubicn)
    x_full = np.stack([cubicn, gx.astype("float32"), gy.astype("float32"), sentineln], axis=-1)
    y_full = (targetn - cubicn)[..., None].astype("float32")

    coords = []
    for _ in range(420):
        r = int(rng.integers(0, SIZE - 128))
        c = int(rng.integers(0, SIZE - 128))
        if weights[r : r + 128, c : c + 128].mean() > 0.35 and not holdout[r : r + 128, c : c + 128].any():
            coords.append((r, c))
    xs = np.stack([x_full[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")
    ys = np.stack([y_full[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")
    ws = np.stack([weights[r : r + 128, c : c + 128] for r, c in coords]).astype("float32")
    split = int(len(xs) * 0.8)

    model = build_model(channels=4)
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

    residual = np.zeros((SIZE, SIZE), dtype="float32")
    count = np.zeros((SIZE, SIZE), dtype="float32")
    for r in range(0, SIZE, 96):
        for c in range(0, SIZE, 96):
            r2, c2 = min(r + 128, SIZE), min(c + 128, SIZE)
            tile = x_full[r:r2, c:c2]
            py, px = 128 - tile.shape[0], 128 - tile.shape[1]
            tile = np.pad(tile, ((0, py), (0, px), (0, 0)), mode="reflect")
            pred = model.predict(tile[None], verbose=0)[0, ..., 0]
            residual[r:r2, c:c2] += pred[: r2 - r, : c2 - c]
            count[r:r2, c:c2] += 1
    predn = np.clip(cubicn + residual / np.maximum(count, 1), 0, 1)
    pred = scaler.inverse_transform(predn.reshape(-1, 1)).reshape(reference.shape).astype("float32")
    save_tif(OUT / "tile570_weighted_cnn_8m.tif", pred, profile, nodata)

    classical = fillnodata(np.where(train_valid, dem, nodata).astype("float32"), mask=train_valid.astype("uint8"), max_search_distance=512)

    report = {
        "clip": {"row": ROW, "col": COL, "size": SIZE, "original_valid_percent": float(valid.mean() * 100)},
        "sentinel_aligned": {
            "nonzero_percent": float((sentinel != 0).mean() * 100),
            "min": float(np.nanmin(sentinel)),
            "max": float(np.nanmax(sentinel)),
        },
        "holdout_pixels": int(eval_mask.sum()),
        "validation_on_hidden_original_8m_pixels": {
            "cubic": metrics(cubic, dem, eval_mask),
            "lanczos": metrics(lanczos, dem, eval_mask),
            "fillnodata_masked_original": metrics(classical, dem, eval_mask),
            "weighted_cnn_with_sentinel_b4": metrics(pred, dem, eval_mask),
        },
        "all_valid_original_pixels_baseline": {
            "cubic": metrics(cubic, dem, valid),
            "lanczos": metrics(lanczos, dem, valid),
            "weighted_cnn_with_sentinel_b4": metrics(pred, dem, valid),
        },
        "training_final": {k: float(v[-1]) for k, v in hist.history.items()},
        "outputs": {
            "clip_original": str(OUT / "tile570_8m_clip_original.tif"),
            "reference_filled": str(OUT / "tile570_8m_reference_filled.tif"),
            "weighted_cnn": str(OUT / "tile570_weighted_cnn_8m.tif"),
            "report": str(OUT / "tile570_report.json"),
        },
    }
    (OUT / "tile570_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
