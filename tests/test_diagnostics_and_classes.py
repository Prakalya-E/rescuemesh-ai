import json

import pytest

from ml.vision import classes
from scripts import day2_diagnostics


def test_diagnostics_survive_missing_data_and_record_each_failure(tmp_path):
    out = tmp_path / "report.json"
    assert day2_diagnostics.main(["--out", str(out), "--root", str(tmp_path), "--skip-routing"]) == 0
    report = json.loads(out.read_text())
    assert {"model_files", "hazard_tables", "weather_files", "facilities", "tsunami_events", "road_zones"} <= set(report)
    for name in ("model_files", "hazard_tables", "weather_files", "tsunami_events"):
        assert "error" in report[name], name                # missing data is reported, never shown as an empty success


def test_diagnostics_refuse_to_overwrite(tmp_path):
    out = tmp_path / "report.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="Refusing"):
        day2_diagnostics.main(["--out", str(out), "--root", str(tmp_path)])


def test_class_definitions_match_the_label_files():
    assert classes.NUM_CLASSES == 2 and classes.CLASS_NAMES == ("not_water", "water")
    assert classes.NO_DATA == -1 and classes.WATER_CLASS == 1
    assert set(classes.LABEL_MEANING) == {-1, 0, 1}
