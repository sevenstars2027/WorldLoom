"""Tests for M3 data provenance, preregistration, and frozen universal parameter integrity."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from core import load_config
from eval.m3_blind_and_ablation import assert_frozen_universal_params

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dirname", [
    "us_electrification_1880_1940",
    "us_it_1970_2010",
    "us_tractors_1910_1960",
    "us_hybrid_corn_1930_1960",
    "us_diesel_locomotives_1935_1960",
    "us_continuous_casting_1965_1995",
    "us_ge_corn_1995_2012",
    "us_dial_telephone_1920_1965",
    "us_cotton_harvester_1948_1970",
])
def test_m3_blind_data_provenance(dirname):
    d = ROOT / "data" / dirname
    with open(d / "manifest.yaml", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    df = pd.read_csv(d / "adoption.csv")
    sources = set(manifest["sources"].keys())
    assert len(sources) >= 3
    assert "year" in df.columns and "source" in df.columns and "notes" in df.columns
    assert df["source"].notna().all()
    for raw in df["source"]:
        for tok in str(raw).split(";"):
            assert tok.strip() in sources, f"undocumented source {tok!r} in {dirname}"
    # Missing cells remain explicitly blank (no fabricated dense grid)
    assert df.isna().any().any()


def test_m3_frozen_universal_parameters_identical():
    uk = load_config(ROOT / "configs" / "uk_textile_1780_1860.yaml")
    for fname in (
        "electrification_1880_1940",
        "it_1970_2010",
        "tractors_1910_1960",
        "hybrid_corn_1930_1960",
        "diesel_locomotives_1935_1960",
        "continuous_casting_1965_1995",
        "ge_corn_1995_2012",
        "dial_telephone_1920_1965",
        "cotton_harvester_1948_1970",
        "ai_us_ict_2022_2026",
    ):
        assert_frozen_universal_params(uk, load_config(ROOT / "configs" / f"{fname}.yaml"), fname)


def test_preregistration_and_locked_criteria():
    with open(ROOT / "eval" / "criteria.yaml", encoding="utf-8") as f:
        c = yaml.safe_load(f)
    assert c["status"] == "LOCKED_FOR_M3_BLIND_TESTS"
    pre = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "v0.2-m3-freeze" in pre
