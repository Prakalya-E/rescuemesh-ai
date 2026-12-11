import numpy as np
import pytest

from ml.vision import baseline
from ml.vision.baseline import box_mean, vh_feature


def noisy_chip(sd, seed):
    rng = np.random.default_rng(seed)
    label = np.zeros((64, 64), dtype=np.int16)
    label[:, :20] = 1
    vh = np.where(label == 1, -25.0, -12.0) + rng.normal(0, sd, label.shape)
    return np.stack([vh + 6.0, vh]).astype(np.float32), label


def test_box_mean_matches_a_naive_average_including_nan_and_edges():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(9, 11)).astype(np.float32)
    a[3, 4] = np.nan
    got = box_mean(a, 3)
    for i in range(9):
        for j in range(11):
            win = a[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
            want = np.nan if np.isnan(a[i, j]) else np.nanmean(win)
            if np.isnan(want):
                assert np.isnan(got[i, j])
            else:
                assert got[i, j] == pytest.approx(want, abs=1e-5)


def test_k1_db_is_the_raw_band_and_even_k_is_rejected():
    image, _ = noisy_chip(1.0, 0)
    assert np.array_equal(vh_feature(image, 1, "db"), image[1])
    with pytest.raises(ValueError):
        vh_feature(image, 4)
    with pytest.raises(ValueError):
        vh_feature(image, 3, "watts")


def test_linear_domain_keeps_a_constant_band_constant():
    image = np.full((2, 16, 16), -15.0, dtype=np.float32)
    assert np.allclose(vh_feature(image, 5, "linear"), -15.0, atol=1e-4)


def test_smoothing_beats_raw_thresholding_on_speckly_synthetic_water():
    train = [noisy_chip(6.0, s) for s in range(3)]
    valid = [noisy_chip(6.0, s) for s in range(10, 12)]
    raw_t, _ = baseline.fit_vh_threshold(train, 1, "db")
    smooth_t, _ = baseline.fit_vh_threshold(train, 7, "db")
    raw = baseline.evaluate(valid, raw_t, 1, "db")["iou_water"]
    smooth = baseline.evaluate(valid, smooth_t, 7, "db")["iou_water"]
    assert smooth > raw + 0.1


def test_sweep_returns_one_row_per_setting_and_scores_only_valid():
    train = [noisy_chip(3.0, 0)]
    valid = [noisy_chip(3.0, 1)]
    rows = baseline.sweep(train, valid, ks=(1, 3), domains=("db", "linear"))
    assert len(rows) == 4 and all("valid" in r and "test" not in r for r in rows)
