import numpy as np
import pytest

from ml.vision.analyze import analyze_chip, validate_radar_chip
from ml.vision.sen1floods11 import pixel_area_m2

GEO = {"pixel_deg": (8.983152841195215e-05, 8.983152841195215e-05), "centre_lat": 26.6}


class StubModel:
    """Scores high where the 5x5-smoothed VH (feature column 3) is dark. Stands in for the trained model."""

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp((X[:, 3] + 18.0) / 2.0))
        return np.column_stack([1 - p, p])


def chip(seed=0, sd=1.0):
    rng = np.random.default_rng(seed)
    vh = np.full((64, 64), -12.0)
    vh[:, :20] = -25.0
    vh = vh + rng.normal(0, sd, vh.shape)
    return np.stack([vh + 6.0, vh]).astype(np.float32)


def test_validation_accepts_a_typical_chip_and_rejects_photos_and_wrong_shapes():
    assert validate_radar_chip(chip()).shape == (2, 64, 64)
    with pytest.raises(ValueError, match="2-band"):
        validate_radar_chip(np.zeros((3, 64, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="floating"):
        validate_radar_chip(np.zeros((2, 64, 64), dtype=np.uint8))
    with pytest.raises(ValueError, match="dB"):
        validate_radar_chip((np.random.default_rng(0).random((2, 64, 64)) * 255).astype(np.float32))
    with pytest.raises(ValueError, match="too small"):
        validate_radar_chip(np.zeros((2, 8, 8), dtype=np.float32))


def test_validation_rejects_a_chip_that_is_mostly_missing():
    image = chip()
    image[:, :, :40] = np.nan
    with pytest.raises(ValueError, match="radar data"):
        validate_radar_chip(image)


def test_area_matches_pixel_count_and_range_brackets_the_best_estimate():
    summary, score = analyze_chip(StubModel(), chip(), GEO, threshold=0.5, uncertain_margin=0.15)
    px = pixel_area_m2(*GEO["pixel_deg"], GEO["centre_lat"])
    assert summary["water_pixels"] == pytest.approx(64 * 20, rel=0.1)
    assert summary["water_area_km2"] == pytest.approx(summary["water_pixels"] * px / 1e6, abs=1e-4)
    assert summary["water_pixels_low"] <= summary["water_pixels"] <= summary["water_pixels_high"]
    assert summary["usable_fraction"] == 1.0 and summary["warnings"] == []
    assert score.shape == (64, 64) and summary["limitations"]


def test_missing_pixels_are_reported_and_not_counted():
    image = chip()
    image[:, 30:40, 30:40] = np.nan
    summary, score = analyze_chip(StubModel(), image, GEO, threshold=0.5)
    assert summary["usable_pixels"] == 64 * 64 - 100 and np.isnan(score[30:40, 30:40]).all()


def test_large_gaps_produce_a_warning():
    image = chip()
    image[:, :, 50:] = np.nan                    # about 22% missing
    summary, _ = analyze_chip(StubModel(), image, GEO, threshold=0.5)
    assert any("no radar data" in w for w in summary["warnings"])


def test_without_georeference_areas_are_none_with_a_warning():
    summary, _ = analyze_chip(StubModel(), chip(), None, threshold=0.5)
    assert summary["water_area_km2"] is None and summary["water_pixels"] > 0
    assert any("georeference" in w for w in summary["warnings"])


def test_model_info_is_passed_through():
    summary, _ = analyze_chip(StubModel(), chip(), GEO, threshold=0.5, model_info={"name": "x", "version": "1"})
    assert summary["model"] == {"name": "x", "version": "1"}
