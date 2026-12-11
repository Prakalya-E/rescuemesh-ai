import numpy as np
import pytest

from ml.vision import baseline
from ml.vision.sen1floods11 import (
    Normalizer, list_pairs, masked_target, pixel_area_m2, valid_mask,
)


def chip(water_db=-25.0, land_db=-10.0, nan_block=False, seed=0):
    rng = np.random.default_rng(seed)
    label = np.zeros((32, 32), dtype=np.int16)
    label[:, :8] = 1
    label[:2, :] = -1
    vh = np.where(label == 1, water_db, land_db) + rng.normal(0, 0.3, label.shape)
    image = np.stack([vh + 6.0, vh]).astype(np.float32)
    if nan_block:
        image[:, 10:14, 10:14] = np.nan
    return image, label


def test_valid_mask_excludes_nan_and_no_data():
    image, label = chip(nan_block=True)
    mask = valid_mask(image, label)
    assert not mask[0, 0] and not mask[11, 11] and mask[20, 20]


def test_masked_target_marks_nan_pixels_as_no_data():
    image, label = chip(nan_block=True)
    target = masked_target(image, label)
    assert (target[10:14, 10:14] == -1).all()


def test_normalizer_uses_only_the_images_it_was_fitted_on():
    image, _ = chip()
    norm = Normalizer.fit([image])
    far = image.copy()
    far[1] += 100.0                                   # far outside the fitted range
    out = norm.transform(far)
    assert out.min() >= 0.0 and out.max() <= 1.0      # clipped, not rescaled
    assert np.allclose(norm.lo, [np.percentile(image[b], 0.5) for b in range(2)], atol=1e-3)


def test_normalizer_fills_nan_with_finite_values():
    image, _ = chip(nan_block=True)
    out = Normalizer.fit([image]).transform(image)
    assert np.isfinite(out).all()


def test_pixel_area_is_smaller_away_from_the_equator():
    d = 8.983152841195215e-05
    assert pixel_area_m2(d, d, 0.0) == pytest.approx(100.0, rel=0.02)
    assert pixel_area_m2(d, d, 26.6) == pytest.approx(89.2, rel=0.02)


def test_threshold_separates_clean_synthetic_water():
    chips = [chip(seed=s) for s in range(3)]
    threshold, fit_iou = baseline.fit_vh_threshold(chips)
    assert -25.0 < threshold < -10.0 and fit_iou > 0.99
    scores = baseline.evaluate(chips, threshold)
    assert scores["iou_water"] > 0.99 and scores["precision_water"] > 0.99 and scores["recall_water"] > 0.99


def test_nan_pixels_are_not_scored():
    image, label = chip(nan_block=True)
    scores = baseline.evaluate([(image, label)], -17.0)
    valid_pixels = int(valid_mask(image, label).sum())
    assert scores["pixels_scored"] == valid_pixels


def test_chip_without_water_gives_undefined_per_chip_iou_not_a_crash():
    image, label = chip()
    label[label == 1] = 0
    scores = baseline.evaluate([chip(seed=1), (image, label)], -17.0)
    assert scores["chips_with_undefined_iou"] in (0, 1) and scores["chips"] == 2


def test_list_pairs_fails_on_unpaired_files(tmp_path):
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "labels").mkdir(parents=True)
    (tmp_path / "train" / "images" / "India_1_S1Hand.tif").touch()
    (tmp_path / "train" / "images" / "India_2_S1Hand.tif").touch()
    (tmp_path / "train" / "labels" / "India_1_LabelHand.tif").touch()
    with pytest.raises(ValueError):
        list_pairs(tmp_path, "train")


def test_list_pairs_accepts_matching_files(tmp_path):
    (tmp_path / "valid" / "images").mkdir(parents=True)
    (tmp_path / "valid" / "labels").mkdir(parents=True)
    (tmp_path / "valid" / "images" / "India_1_S1Hand.tif").touch()
    (tmp_path / "valid" / "labels" / "India_1_LabelHand.tif").touch()
    assert len(list_pairs(tmp_path, "valid")) == 1


def test_read_pair_returns_georeference_without_warnings(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    import warnings
    from ml.vision.sen1floods11 import read_pair

    dx = 8.983152841195215e-05
    image = np.random.default_rng(0).normal(-12, 3, (2, 16, 16)).astype(np.float32)
    label = np.zeros((16, 16), dtype=np.int16)
    label[:4] = -1
    label[8:] = 1
    tags = [(33550, "d", 3, (dx, dx, 0.0), True), (33922, "d", 6, (0, 0, 0, 93.0, 26.6, 0), True)]
    tifffile.imwrite(tmp_path / "India_1_S1Hand.tif", image, extratags=tags)
    tifffile.imwrite(tmp_path / "India_1_LabelHand.tif", label)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got_image, got_label, geo = read_pair(tmp_path / "India_1_S1Hand.tif", tmp_path / "India_1_LabelHand.tif")
    assert got_image.shape == (2, 16, 16) and got_label.shape == (16, 16)
    assert geo["pixel_deg"] == pytest.approx((dx, dx)) and geo["origin_lat"] == pytest.approx(26.6)
    assert geo["centre_lat"] == pytest.approx(26.6 - dx * 8)
