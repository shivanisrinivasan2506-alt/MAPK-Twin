"""Headless Streamlit runs (AppTest). Uses SYNTHETIC data only."""
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import synthetic_study as syn
from mapk_twin import pipeline
from mapk_twin.paths import Layout

ROOT = Path(__file__).resolve().parent.parent


def _app_copy(tmp_path, with_data, monkeypatch=None):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    shutil.copy(ROOT / "app.py", app_dir / "app.py")
    if with_data:
        lay = Layout(tmp_path / "out").ensure()
        syn.build(lay.raw)
        pipeline.run_sample_master(lay, syn.STUDY)
        pipeline.run_variants(lay, syn.STUDY)
        pipeline.run_profiles(lay, syn.STUDY)
        (app_dir / "data").mkdir()
        shutil.copy(lay.inputs / "tcga_luad_boolean_inputs.csv", app_dir / "data" / "tcga_luad_cohort.csv")
        monkeypatch.setenv("MAPK_TWIN_COHORT", str(app_dir / "data" / "tcga_luad_cohort.csv"))
    return app_dir / "app.py"


def test_app_runs_on_legacy_synthetic_cohort(tmp_path):
    at = AppTest.from_file(str(_app_copy(tmp_path, False)), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("SYNTHETIC" in w.value for w in at.warning)


def test_app_runs_on_three_state_cohort_and_shows_unknown(tmp_path, monkeypatch):
    at = AppTest.from_file(str(_app_copy(tmp_path, True, monkeypatch)), default_timeout=90).run()
    assert not at.exception, at.exception
    sel = at.selectbox[0]
    assert len(sel.options) == 12                       # every selected patient is selectable, not a subset
    sel.select(syn.P(6)).run()   # unprofiled patient
    assert not at.exception, at.exception
    assert any("UNKNOWN" in w.value for w in at.warning)
    assert any(m.value == "INDETERMINATE" for m in at.metric)
    sel.select(syn.P(10)).run()  # EGFR exon-20 insertion
    assert not at.exception, at.exception
