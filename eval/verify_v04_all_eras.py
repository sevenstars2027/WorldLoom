"""Verify v0.4 trained universal behavioral coefficients across all 4 historical revolutions.

Checks BOTH macro historical validation AND 8-dimension real-world micro-human realism
on UK Textile (1780-1860), US Electrification (1880-1940), US IT (1970-2010), and
strictly held-out US Tractors (1910-1960), and refreshes DuckDB runs for the Observatory UI.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core import load_config, run, save_duckdb
from eval.m3_blind_and_ablation import assert_frozen_universal_params, evaluate_blind_scenario
from eval.metrics_eval import evaluate_uk_textile
from eval.micro_realism import evaluate_micro_realism

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CRIT_PATH = ROOT / "eval" / "criteria.yaml"


def main() -> None:
    with open(CRIT_PATH, encoding="utf-8") as f:
        crit = yaml.safe_load(f)

    uk_cfg = load_config(ROOT / "configs" / "uk_textile_1780_1860.yaml")
    elec_cfg = load_config(ROOT / "configs" / "electrification_1880_1940.yaml")
    it_cfg = load_config(ROOT / "configs" / "it_1970_2010.yaml")
    trac_cfg = load_config(ROOT / "configs" / "tractors_1910_1960.yaml")

    for name, cfg in [("electrification", elec_cfg), ("it", it_cfg), ("tractors", trac_cfg)]:
        assert_frozen_universal_params(uk_cfg, cfg, name)
    print("OK: Universal parameters (firm, labor, households, behavior, bank rules) are 100% IDENTICAL across all 4 eras.\n")

    summary = {}
    scenarios = [
        ("uk_textile_1780_1860", uk_cfg, "uk", None, None, None),
        ("electrification_1880_1940", elec_cfg, "blind", ROOT / "data/us_electrification_1880_1940/adoption.csv", "mech_drive_elec_share", "pen_cap_A_k1"),
        ("it_1970_2010", it_cfg, "blind", ROOT / "data/us_it_1970_2010/adoption.csv", "workplace_computer_share", "emp_share_A_k1"),
        ("tractors_1910_1960", trac_cfg, "blind", ROOT / "data/us_tractors_1910_1960/adoption.csv", "farms_with_tractors_share", "firm_share_A_k1"),
    ]

    for name, cfg, kind, csv_p, obs_col, sim_col in scenarios:
        t0 = time.perf_counter()
        w = run(cfg, seed=42)
        dt = time.perf_counter() - t0
        save_duckdb(RUNS / f"{name}_seed42.duckdb", w)
        df = pd.DataFrame(w.metrics)
        if sim_col == "firm_share_A_k1":
            tot_f = df["firms_A_k0"] + df["firms_A_k1"]
            df["firm_share_A_k1"] = np.where(tot_f > 0, df["firms_A_k1"] / np.maximum(tot_f, 1), np.nan)

        mr = evaluate_micro_realism(df)
        if kind == "uk":
            ev = evaluate_uk_textile(df, cfg, ROOT / "data/uk_textile_1780_1860", CRIT_PATH)
            ch = ev["checks"]
            n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
            n_tot = len(ch) - 1
            failed = [k for k, v in ch.items() if k != "all_passed" and not v]
            macro_line = (
                f"MACRO {n_ok}/{n_tot} | out50={ev['pen_out']['t50_sim']:.1f} (obs {ev['pen_out']['t50_obs']:.1f}, MAE={ev['pen_out']['mae_sim']:.3f}) "
                f"| cap50={ev['pen_cap']['t50_sim']:.1f} (obs {ev['pen_cap']['t50_obs']:.1f}, MAE={ev['pen_cap']['mae_sim']:.3f})"
            )
            summary[name] = {
                "macro_passed": f"{n_ok}/{n_tot}",
                "macro_failed": failed,
                "out_t50": round(ev["pen_out"]["t50_sim"], 2),
                "cap_t50": round(ev["pen_cap"]["t50_sim"], 2),
                "out_mae": round(ev["pen_out"]["mae_sim"], 4),
                "cap_mae": round(ev["pen_cap"]["mae_sim"], 4),
                "micro_passed": f"{mr['passed_count']}/{mr['total_count']}",
                "micro_score": mr["composite_score"],
                "micro_dims": mr["dimensions"],
                "config_hash": w.cfg_hash,
                "final_state_hash": w.hashes[-1],
            }
        else:
            ev = evaluate_blind_scenario(df, cfg, csv_p, obs_col, sim_col, crit)
            ch = ev["checks"]
            n_ok = sum(1 for k, v in ch.items() if k != "all_passed" and v)
            n_tot = len(ch) - 1
            failed = [k for k, v in ch.items() if k != "all_passed" and not v]
            macro_line = (
                f"MACRO {n_ok}/{n_tot} | t50={ev['t50_sim']:.1f} (obs {ev['t50_obs']:.1f}, err={ev['t50_err']:.1f}y) "
                f"| MAE={ev['mae_sim']:.3f} vs S-curve={ev['mae_s_curve']:.3f}"
            )
            summary[name] = {
                "macro_passed": f"{n_ok}/{n_tot}",
                "macro_failed": failed,
                "t50_sim": round(float(ev["t50_sim"]), 2),
                "t50_obs": round(float(ev["t50_obs"]), 2),
                "mae_sim": round(float(ev["mae_sim"]), 4),
                "mae_s_curve": round(float(ev["mae_s_curve"]), 4),
                "micro_passed": f"{mr['passed_count']}/{mr['total_count']}",
                "micro_score": mr["composite_score"],
                "micro_dims": mr["dimensions"],
                "config_hash": w.cfg_hash,
                "final_state_hash": w.hashes[-1],
            }

        print(f"=== {name} ({dt:.1f}s) ===")
        print(" ", macro_line, f"| failed={failed}" if failed else "| ALL PASSED")
        print(f"  MICRO {mr['passed_count']}/{mr['total_count']} (score={mr['composite_score']}/100)")
        for d in mr["dimensions"]:
            print(f"    [{'PASS' if d['passed'] else 'FAIL'}] {d['score']:5.1f} | {d['key']:32s} | {d['sim_display']}")
        print()

    (RUNS / "v04_all_eras_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
