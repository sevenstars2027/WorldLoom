"""Tests for M2 historical data provenance, baselines, criteria and evaluation pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.baselines import crossing_year, mae, no_change_baseline, simple_s_curve_extrapolation
from eval.metrics_eval import load_uk_textile_data

ROOT = Path(__file__).resolve().parents[1]
DATA_UK = ROOT / "data" / "uk_textile_1780_1860"
CRITERIA = ROOT / "eval" / "criteria.yaml"
BENCH = ROOT / "data" / "micro_benchmarks" / "benchmarks.yaml"


def test_uk_data_provenance_complete():
    adopt, wages, manifest = load_uk_textile_data(DATA_UK)
    sources = set(manifest["sources"].keys())
    assert len(sources) >= 8
    for name, df in (("weaving_adoption.csv", adopt), ("wages_and_productivity.csv", wages)):
        assert "year" in df.columns and "source" in df.columns and "notes" in df.columns
        assert df["source"].notna().all(), f"missing source in {name}"
        for raw_src in df["source"]:
            for token in str(raw_src).split(";"):
                assert token.strip() in sources, f"undocumented source {token!r} in {name}"
    # Missing years must explicitly stay NaN (not fabricated/interpolated into a dense annual grid)
    assert adopt["power_looms_gb"].isna().any()
    assert adopt["factory_operatives_uk"].isna().any()
    assert wages["weaving_prod_ratio"].isna().any()


def test_micro_benchmarks_cited():
    with open(BENCH, encoding="utf-8") as f:
        b = yaml.safe_load(f)
    for sec in ("behavioral_parameters", "micro_validation_targets"):
        for key, item in b[sec].items():
            assert item.get("source"), f"missing citation for {sec}.{key}"


def test_criteria_file_valid():
    with open(CRITERIA, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    assert c["macro_criteria"]["inflection_year_max_abs_error"] <= 10.0
    assert c["macro_criteria"]["require_exact_conservation"] is True
    assert 0.0 < c["baseline_settings"]["simple_s_curve_fit_max_pen"] <= 0.30


def test_baselines_math():
    years = np.array([1800.0, 1810.0, 1820.0, 1830.0, 1840.0, 1850.0])
    # Pure logistic centered at 1830 with k=0.2
    true = 1.0 / (1.0 + np.exp(-0.2 * (years - 1830.0)))
    nc = no_change_baseline(years, years, true)
    assert np.allclose(nc, true[0])
    sc = simple_s_curve_extrapolation(years, years, true, fit_max_pen=0.20)
    assert abs(sc["t50"] - 1830.0) < 1e-6
    assert mae(sc["pred"], true) < 1e-6
    assert abs(crossing_year(years, true, 0.5) - 1830.0) < 1e-6


def test_uk_textile_calibration_passes_criteria():
    from core import load_config, run
    from eval.metrics_eval import evaluate_uk_textile

    cfg_path = ROOT / "configs" / "uk_textile_1780_1860.yaml"
    cfg = load_config(cfg_path)
    # Run at 1/4 scale (with learn_c0 scaled identically) for fast CI verification
    cfg["scale"] = {"workers": 2000, "owners": 200, "regions": 4}
    cfg["initial"]["firms"] = {"A.k0": 60, "B.k0": 100}
    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["learn_c0"] = float(t["learn_c0"]) * 0.25
    w = run(cfg, seed=42)
    df = pd.DataFrame(w.metrics)
    ev = evaluate_uk_textile(df, cfg, DATA_UK, CRITERIA)
    assert ev["max_conservation_residual"] == 0
    assert ev["checks"]["inflection_out_within_10y"]
    assert ev["checks"]["inflection_cap_within_10y"]
    assert ev["checks"]["pen_out_beats_no_change"] and ev["checks"]["pen_out_beats_s_curve"]
    assert ev["checks"]["old_job_beats_no_change"]
    assert ev["checks"]["direction_old_job_decline"]
    assert ev["checks"]["direction_wage_divergence"]
    assert ev["checks"]["direction_productivity_jump"]
    assert ev["checks"]["micro_precautionary_saving"]

