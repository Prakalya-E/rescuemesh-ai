import numpy as np
import pytest

pytest.importorskip("xgboost")

from ml.vision import baseline, pixel_classifier as pc
from ml.vision.sen1floods11 import masked_target


def chip(seed, sd=6.0):
    rng = np.random.default_rng(seed)
    label = np.zeros((64, 64), dtype=np.int16)
    label[:, :20] = 1
    label[:3] = -1
    vh = np.where(label == 1, -25.0, -12.0) + rng.normal(0, sd, label.shape)
    vv = vh + 6.0 + rng.normal(0, 1.0, label.shape)
    return np.stack([vv, vh]).astype(np.float32), label


def prepared(seeds):
    chips = [chip(s) for s in seeds]
    feats = [pc.pixel_features(i) for i, _ in chips]
    targets = [masked_target(i, l).ravel() for i, l in chips]
    return chips, feats, targets


def test_feature_rows_match_names_and_keep_nan():
    image, _ = chip(0)
    image[:, 5:8, 5:8] = np.nan
    feats = pc.pixel_features(image)
    assert feats.shape == (64 * 64, len(pc.FEATURE_NAMES))
    assert np.isnan(feats[5 * 64 + 5]).any()
    assert np.isfinite(feats[40 * 64 + 40]).all()


def test_sample_rows_skips_unusable_pixels_caps_per_chip_and_is_repeatable():
    _, feats, targets = prepared([0, 1])
    X, y = pc.sample_rows(feats, targets, per_chip=500, seed=3)
    assert len(y) == 1000 and set(np.unique(y)) <= {0, 1}
    X2, y2 = pc.sample_rows(feats, targets, per_chip=500, seed=3)
    assert np.array_equal(X, X2) and np.array_equal(y, y2)


def test_classifier_beats_the_raw_threshold_on_speckly_synthetic_chips():
    tr_chips, tr_f, tr_t = prepared([0, 1, 2])
    va_chips, va_f, va_t = prepared([10, 11])
    rows, _ = pc.sweep(tr_f, tr_t, va_f, va_t, depths=(3,), trees=(40,), thresholds=(0.5,), per_chip=3000)
    thr, _ = baseline.fit_vh_threshold(tr_chips, 1, "db")
    raw = baseline.evaluate(va_chips, thr)["iou_water"]
    assert rows[0]["valid"]["iou_water"] > raw + 0.1


def test_score_map_is_nan_only_where_the_radar_is_missing():
    tr_chips, tr_f, tr_t = prepared([0, 1])
    X, y = pc.sample_rows(tr_f, tr_t, per_chip=2000)
    model = pc.make_model(3, 30)
    model.fit(X, y)
    image, _ = chip(5)
    image[:, 10:12, 10:12] = np.nan
    score = pc.predict_score_map(model, image)
    assert score.shape == (64, 64)
    assert np.isnan(score[10:12, 10:12]).all() and np.isfinite(np.delete(score.ravel(), [10 * 64 + 10, 10 * 64 + 11, 11 * 64 + 10, 11 * 64 + 11])).all()
    assert 0.0 <= np.nanmin(score) and np.nanmax(score) <= 1.0


def test_save_and_load_roundtrip_and_refuse_overwrite(tmp_path):
    _, feats, targets = prepared([0])
    X, y = pc.sample_rows(feats, targets, per_chip=2000)
    model = pc.make_model(3, 20)
    model.fit(X, y)
    path = tmp_path / "m.json"
    pc.save_model(model, path, {"name": "t"})
    assert (tmp_path / "m.meta.json").exists()
    loaded = pc.load_model(path)
    assert np.allclose(model.predict_proba(X)[:, 1], loaded.predict_proba(X)[:, 1], atol=1e-6)
    with pytest.raises(FileExistsError):
        pc.save_model(model, path, {"name": "t"})
