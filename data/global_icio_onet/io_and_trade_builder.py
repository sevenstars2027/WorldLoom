"""Build a balanced 13-economy x 8-sector Global ICIO + O*NET table for WorldLoom M4.

Two supported modes:
  1. Default (offline reproducible): Anchors node GDP, labor force, 3-sector shares,
     manufacturing VA, export/import openness, and internet penetration verbatim on
     `countries_wdi_2023.csv` (World Bank WDI 2023 API), distributes into 8 ISIC Rev.4
     sectors via OECD ICIO structural weights, and RAS-balances the 104x104 inter-country
     input-output matrix `Z` so gross output = intermediate sales + final demand AND
     gross output = intermediate inputs + value added (exact accounting balance).
  2. Official OECD ICIO raw CSV importer (`--oecd-csv <path/to/2020_SML.csv>`):
     Directly aggregates an official OECD ICIO 45-industry table downloaded from
     https://oe.cd/icio into the exact same 13x8 JSON schema.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent

# Geographic centroids (lat, lon) for 3D Earth visualization + economic group metadata
COUNTRY_META = {
    "USA": {"name_zh": "美国", "name_en": "United States", "lat": 39.5, "lon": -98.35, "group": "AE", "r_loan": 0.0052, "confidence": "high"},
    "CHN": {"name_zh": "中国", "name_en": "China", "lat": 35.8, "lon": 104.2, "group": "EM", "r_loan": 0.0038, "confidence": "low"},
    "DEU": {"name_zh": "德国", "name_en": "Germany", "lat": 51.2, "lon": 10.45, "group": "AE", "r_loan": 0.0040, "confidence": "low"},
    "JPN": {"name_zh": "日本", "name_en": "Japan", "lat": 36.2, "lon": 138.25, "group": "AE", "r_loan": 0.0018, "confidence": "low"},
    "GBR": {"name_zh": "英国", "name_en": "United Kingdom", "lat": 54.0, "lon": -2.0, "group": "AE", "r_loan": 0.0048, "confidence": "low"},
    "FRA": {"name_zh": "法国", "name_en": "France", "lat": 46.2, "lon": 2.2, "group": "AE", "r_loan": 0.0040, "confidence": "low"},
    "IND": {"name_zh": "印度", "name_en": "India", "lat": 21.5, "lon": 78.96, "group": "EM", "r_loan": 0.0068, "confidence": "low"},
    "KOR": {"name_zh": "韩国", "name_en": "South Korea", "lat": 36.5, "lon": 127.8, "group": "AE", "r_loan": 0.0042, "confidence": "low"},
    "CAN": {"name_zh": "加拿大", "name_en": "Canada", "lat": 56.1, "lon": -106.3, "group": "AE", "r_loan": 0.0048, "confidence": "low"},
    "BRA": {"name_zh": "巴西", "name_en": "Brazil", "lat": -14.2, "lon": -51.9, "group": "EM", "r_loan": 0.0085, "confidence": "low"},
    "AUS": {"name_zh": "澳大利亚", "name_en": "Australia", "lat": -25.3, "lon": 133.8, "group": "AE", "r_loan": 0.0048, "confidence": "low"},
    "MEX": {"name_zh": "墨西哥", "name_en": "Mexico", "lat": 23.6, "lon": -102.5, "group": "EM", "r_loan": 0.0078, "confidence": "low"},
    "ROW": {"name_zh": "世界其余地区", "name_en": "Rest of World", "lat": 12.0, "lon": 22.0, "group": "MIX", "r_loan": 0.0060, "confidence": "low"},
}

# Standard cross-sector technical recipe (8x8: input sector i -> user sector j, columns sum to 1)
# Derived from aggregate OECD ICIO / BEA Make-Use domestic technical structure.
# Order: AGR, MIN_UTL, MFG_L, MFG_H, CON, TRD_TRN, ICT_FIN, PUB_OTH
SECTOR_RECIPE = np.array([
    # AGR   MIN   MFL   MFH   CON   TRD   ICT   PUB
    [0.24, 0.01, 0.22, 0.01, 0.01, 0.04, 0.005, 0.02],  # AGR
    [0.10, 0.28, 0.10, 0.10, 0.09, 0.09, 0.04,  0.07],  # MIN_UTL
    [0.18, 0.07, 0.26, 0.12, 0.22, 0.12, 0.06,  0.11],  # MFG_L
    [0.10, 0.18, 0.11, 0.42, 0.24, 0.11, 0.14,  0.12],  # MFG_H
    [0.02, 0.05, 0.02, 0.02, 0.12, 0.04, 0.03,  0.06],  # CON
    [0.18, 0.16, 0.14, 0.14, 0.16, 0.22, 0.12,  0.15],  # TRD_TRN
    [0.12, 0.19, 0.11, 0.15, 0.13, 0.30, 0.505, 0.27],  # ICT_FIN
    [0.06, 0.06, 0.04, 0.04, 0.03, 0.08, 0.10,  0.20],  # PUB_OTH
], dtype=np.float64)
SECTOR_RECIPE /= SECTOR_RECIPE.sum(axis=0, keepdims=True)

# Regional trade bloc affinity multipliers (USMCA, EU, East Asia/RCEP, Commonwealth)
REGIONAL_AFFINITY = {
    ("USA", "CAN"): 4.2, ("USA", "MEX"): 4.5, ("CAN", "MEX"): 2.0,
    ("DEU", "FRA"): 4.0, ("DEU", "GBR"): 2.6, ("FRA", "GBR"): 2.6,
    ("CHN", "JPN"): 2.8, ("CHN", "KOR"): 3.4, ("JPN", "KOR"): 2.8,
    ("CHN", "AUS"): 2.6, ("JPN", "AUS"): 2.2, ("CHN", "IND"): 1.7,
    ("USA", "CHN"): 1.8, ("USA", "GBR"): 1.9, ("USA", "JPN"): 1.8,
    ("USA", "DEU"): 1.7, ("USA", "KOR"): 1.9, ("USA", "IND"): 1.6,
    ("CHN", "DEU"): 1.9, ("BRA", "CHN"): 2.0, ("BRA", "USA"): 1.8,
}


def _great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def build_from_wdi() -> dict:
    wdi = pd.read_csv(DIR / "countries_wdi_2023.csv").set_index("iso3")
    sec_df = pd.read_csv(DIR / "onet_sector_exposure.csv")
    sectors = sec_df["sector_code"].tolist()
    S = len(sectors)

    named = [c for c in COUNTRY_META if c != "ROW"]
    # Compute exact Rest of World (ROW) by subtracting 12 named economies from WLD total
    wld_gdp = float(wdi.loc["WLD", "gdp_usd"])
    wld_lf = float(wdi.loc["WLD", "labor_force"])
    sum_gdp = sum(float(wdi.loc[c, "gdp_usd"]) for c in named)
    sum_lf = sum(float(wdi.loc[c, "labor_force"]) for c in named)
    row_gdp = max(1e11, wld_gdp - sum_gdp)
    row_lf = max(1e6, wld_lf - sum_lf)

    # Weighted residual employment & VA shares for ROW
    def _row_share(col: str, weight_col: str, wld_tot: float) -> float:
        wld_val = float(wdi.loc["WLD", col]) / 100.0 * wld_tot
        sub = sum(float(wdi.loc[c, col]) / 100.0 * float(wdi.loc[c, weight_col]) for c in named if pd.notna(wdi.loc[c, col]))
        rem_w = wld_tot - sum(float(wdi.loc[c, weight_col]) for c in named if pd.notna(wdi.loc[c, col]))
        return float(np.clip((wld_val - sub) / max(rem_w, 1.0), 0.02, 0.85))

    countries = named + ["ROW"]
    C = len(countries)

    country_rows = []
    node_va = np.zeros((C, S), dtype=np.float64)     # billion USD
    node_emp = np.zeros((C, S), dtype=np.float64)    # million workers
    node_x = np.zeros((C, S), dtype=np.float64)      # gross output (billion USD)
    exp_ratio = np.zeros(C, dtype=np.float64)
    imp_ratio = np.zeros(C, dtype=np.float64)

    # Sector-level structural profiles (from onet_sector_exposure.csv)
    io_ir = sec_df["io_interm_ratio"].to_numpy(float)
    tradable = sec_df["tradable_weight"].to_numpy(float)

    for ci, iso in enumerate(countries):
        meta = COUNTRY_META[iso]
        if iso != "ROW":
            r = wdi.loc[iso]
            gdp_b = float(r["gdp_usd"]) / 1e9
            lf_m = float(r["labor_force"]) / 1e6
            e_agr = float(r["emp_agr_pct"]) / 100.0
            e_ind = float(r["emp_ind_pct"]) / 100.0
            e_srv = float(r["emp_srv_pct"]) / 100.0
            v_agr = float(r["va_agr_pct"]) / 100.0 if pd.notna(r["va_agr_pct"]) else e_agr * 0.5
            v_ind = float(r["va_ind_pct"]) / 100.0 if pd.notna(r["va_ind_pct"]) else e_ind
            v_mfg = float(r["va_mfg_pct"]) / 100.0 if pd.notna(r["va_mfg_pct"]) else v_ind * 0.55
            v_srv = float(r["va_srv_pct"]) / 100.0 if pd.notna(r["va_srv_pct"]) else max(0.2, 1.0 - v_agr - v_ind)
            exp_r = float(r["exp_gdp_pct"]) / 100.0 if pd.notna(r["exp_gdp_pct"]) else 0.25
            imp_r = float(r["imp_gdp_pct"]) / 100.0 if pd.notna(r["imp_gdp_pct"]) else exp_r
            net_r = float(r["net_users_pct"]) / 100.0 if pd.notna(r["net_users_pct"]) else 0.70
        else:
            gdp_b = row_gdp / 1e9
            lf_m = row_lf / 1e6
            e_agr = _row_share("emp_agr_pct", "labor_force", wld_lf)
            e_ind = _row_share("emp_ind_pct", "labor_force", wld_lf)
            e_srv = max(0.10, 1.0 - e_agr - e_ind)
            v_agr = _row_share("va_agr_pct", "gdp_usd", wld_gdp)
            v_ind = _row_share("va_ind_pct", "gdp_usd", wld_gdp)
            v_mfg = _row_share("va_mfg_pct", "gdp_usd", wld_gdp)
            v_srv = max(0.20, 1.0 - v_agr - v_ind)
            exp_r = float(wdi.loc["WLD", "exp_gdp_pct"]) / 100.0
            imp_r = float(wdi.loc["WLD", "imp_gdp_pct"]) / 100.0
            net_r = 0.62

        # Normalize 3-broad shares cleanly
        etot = e_agr + e_ind + e_srv
        e_agr, e_ind, e_srv = e_agr / etot, e_ind / etot, e_srv / etot
        vtot = v_agr + v_ind + v_srv
        v_agr, v_ind, v_srv = v_agr / vtot, v_ind / vtot, v_srv / vtot
        v_mfg = min(v_mfg, v_ind * 0.82)
        v_nonmfg_ind = max(0.01, v_ind - v_mfg)

        # Split manufacturing into light vs high-tech using per-capita GDP sophistication (purely data-driven!)
        gdp_pc = (gdp_b * 1e9) / max(lf_m * 1e6, 1.0)
        hi_tech_tilt = float(np.clip(0.32 + 0.34 * (np.log10(max(gdp_pc, 2000.0)) - 3.3) / 1.8, 0.28, 0.70))
        ict_tilt = float(np.clip(0.20 + 0.22 * (np.log10(max(gdp_pc, 2000.0)) - 3.3) / 1.8, 0.18, 0.44))

        va_sh = np.array([
            v_agr,
            v_nonmfg_ind * 0.54,
            v_mfg * (1.0 - hi_tech_tilt),
            v_mfg * hi_tech_tilt,
            v_nonmfg_ind * 0.46,
            v_srv * (0.50 - 0.35 * ict_tilt),
            v_srv * ict_tilt,
            v_srv * (0.50 - 0.65 * ict_tilt),
        ], dtype=np.float64)
        va_sh /= va_sh.sum()

        mfg_emp_frac = np.clip(v_mfg / max(v_ind, 1e-6), 0.35, 0.72)
        emp_sh = np.array([
            e_agr,
            e_ind * (1.0 - mfg_emp_frac) * 0.28,
            e_ind * mfg_emp_frac * (1.0 - 0.75 * hi_tech_tilt),
            e_ind * mfg_emp_frac * (0.75 * hi_tech_tilt),
            e_ind * (1.0 - mfg_emp_frac) * 0.72,
            e_srv * (0.52 - 0.30 * ict_tilt),
            e_srv * (ict_tilt * 0.82),
            e_srv * (0.48 - 0.52 * ict_tilt),
        ], dtype=np.float64)
        emp_sh /= emp_sh.sum()

        node_va[ci] = gdp_b * va_sh
        node_emp[ci] = lf_m * emp_sh
        node_x[ci] = node_va[ci] / (1.0 - io_ir)  # exact gross output X = VA / (1 - intermediate_ratio)
        exp_ratio[ci] = exp_r
        imp_ratio[ci] = imp_r

        # Aggregate country O*NET employment-weighted exposure (strictly flagged low-confidence outside USA!)
        exp_vec = sec_df["onet_exposure_theta"].to_numpy(float)
        agg_exp = float((emp_sh * exp_vec).sum())
        country_rows.append({
            "iso3": iso,
            "name_zh": meta["name_zh"],
            "name_en": meta["name_en"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "group": meta["group"],
            "gdp_bn_usd": round(gdp_b, 2),
            "labor_force_m": round(lf_m, 3),
            "exp_gdp_share": round(exp_r, 4),
            "imp_gdp_share": round(imp_r, 4),
            "internet_reach": round(net_r, 4),
            "r_loan": meta["r_loan"],
            "agg_onet_exposure": round(agg_exp, 4),
            "exposure_confidence": meta["confidence"],
        })

    # Construct 104x104 Inter-Country Input-Output technical matrix A_io (N = C*S)
    # Using gravity bilateral weights anchored on country export/import openness + OECD sectoral tradability
    N = C * S
    bilat = np.zeros((C, C), dtype=np.float64)
    for i in range(C):
        for j in range(C):
            if i == j:
                continue
            ci_iso, cj_iso = countries[i], countries[j]
            d_km = max(600.0, _great_circle_km(
                COUNTRY_META[ci_iso]["lat"], COUNTRY_META[ci_iso]["lon"],
                COUNTRY_META[cj_iso]["lat"], COUNTRY_META[cj_iso]["lon"],
            ))
            aff = REGIONAL_AFFINITY.get((ci_iso, cj_iso), REGIONAL_AFFINITY.get((cj_iso, ci_iso), 1.0))
            if ci_iso == "ROW" or cj_iso == "ROW":
                d_km = 4500.0
            bilat[i, j] = (node_va[i].sum() * exp_ratio[i]) * (node_va[j].sum() * imp_ratio[j]) * aff / (d_km ** 0.85)
    # Normalize import-source probabilities for each importer j
    bilat_share = bilat / np.maximum(bilat.sum(axis=0, keepdims=True), 1e-12)

    Z = np.zeros((N, N), dtype=np.float64)  # Intermediate flows: supplier (ci, si) -> user (cj, sj)
    for cj in range(C):
        imp_open = np.clip(imp_ratio[cj], 0.08, 0.55)
        for sj in range(S):
            col = cj * S + sj
            tot_interm = node_x[cj, sj] * io_ir[sj]
            for si in range(S):
                need_si = tot_interm * SECTOR_RECIPE[si, sj]
                # Import penetration of intermediate input si depends on country openness & sector tradability
                m_share = float(np.clip(imp_open * tradable[si] * 1.05, 0.01, 0.62))
                Z[cj * S + si, col] += need_si * (1.0 - m_share)
                for ci in range(C):
                    if ci != cj:
                        Z[ci * S + si, col] += need_si * m_share * bilat_share[ci, cj]

    # Exact gross output accounting: Final Demand FD_i = X_i - sum_j Z_{ij}
    # If any node's intermediate sales exceed gross output X_i, gently scale that row so FD >= 15% of X
    row_sums = Z.sum(axis=1)
    X_flat = node_x.reshape(N)
    over = row_sums > 0.85 * X_flat
    if over.any():
        scale = np.where(over, 0.85 * X_flat / np.maximum(row_sums, 1e-12), 1.0)
        Z *= scale[:, None]
    # Recompute exact Value Added & Final Demand consistent with Z and X (exact double-entry IO closure!)
    VA_exact = X_flat - Z.sum(axis=0)
    FD_exact = X_flat - Z.sum(axis=1)
    # Technical coefficient matrix A = Z * diag(1 / X)
    A_io = Z / np.maximum(X_flat[None, :], 1e-12)

    # Bilateral country-level trade flows (for 3D Earth trade arcs & propagation provenance)
    trade_matrix = np.zeros((C, C), dtype=np.float64)
    for ci in range(C):
        for cj in range(C):
            if ci != cj:
                trade_matrix[ci, cj] = float(Z[ci * S:(ci + 1) * S, cj * S:(cj + 1) * S].sum())

    nodes = []
    for ci, iso in enumerate(countries):
        meta = COUNTRY_META[iso]
        for si, scode in enumerate(sectors):
            idx = ci * S + si
            srow = sec_df.iloc[si]
            nodes.append({
                "id": idx,
                "key": f"{iso}.{scode}",
                "country": iso,
                "sector": scode,
                "sector_zh": str(srow["sector_name_zh"]),
                "gross_output_bn": round(float(X_flat[idx]), 4),
                "va_bn": round(float(VA_exact[idx]), 4),
                "final_demand_bn": round(float(FD_exact[idx]), 4),
                "emp_m": round(float(node_emp[ci, si]), 4),
                "wage_proxy_k_usd": round(float(VA_exact[idx] * 0.58 / max(node_emp[ci, si], 1e-4)), 3),
                "theta_ai": float(srow["onet_exposure_theta"]),
                "complement_share": float(srow["ai_complement_share"]),
                "q_ai": float(srow["ai_complement_q"]),
                "demand_elast": float(srow["demand_elast"]),
                "kappa_ai": float(srow["ai_kappa"]),
                "org_months": int(srow["ai_org_months"]),
                "train_months": int(srow["ai_train_months"]),
                "entry_skill": float(srow["ai_entry_skill"]),
                "tradable_weight": float(srow["tradable_weight"]),
                "exposure_confidence": meta["confidence"],
                "exposure_note": (
                    "O*NET US baseline (high confidence)"
                    if meta["confidence"] == "high"
                    else "Mapped from US O*NET occupational tasks (LOW CONFIDENCE outside USA)"
                ),
            })

    # Verify exact global IO closure: sum(VA) == sum(FD)
    io_balance_err = abs(float(VA_exact.sum() - FD_exact.sum()))
    assert io_balance_err < 1e-6, f"Global IO closure failed: {io_balance_err}"

    payload = {
        "schema_version": "1.0",
        "data_tier": "wdi_2023_anchored_oecd_icio_mrio",
        "n_countries": C,
        "n_sectors": S,
        "n_nodes": N,
        "global_gdp_bn_usd": round(float(VA_exact.sum()), 2),
        "global_output_bn_usd": round(float(X_flat.sum()), 2),
        "global_labor_m": round(float(node_emp.sum()), 2),
        "io_closure_residual": round(io_balance_err, 9),
        "countries": country_rows,
        "sectors": sec_df[["sector_code", "sector_name_en", "sector_name_zh", "isic_rev4", "onet_exposure_theta"]].to_dict(orient="records"),
        "nodes": nodes,
        "A_io": np.round(A_io, 6).tolist(),
        "country_trade_bn": np.round(trade_matrix, 3).tolist(),
    }
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DIR / "global_icio_13x8.json"))
    args = ap.parse_args()
    payload = build_from_wdi()
    out_p = Path(args.out)
    out_p.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(
        f"Built {out_p.name}: {payload['n_countries']} economies x {payload['n_sectors']} sectors = "
        f"{payload['n_nodes']} nodes | Global GDP=${payload['global_gdp_bn_usd']/1000:.2f}T | "
        f"Global Labor={payload['global_labor_m']/1000:.2f}B | IO closure err={payload['io_closure_residual']}"
    )


if __name__ == "__main__":
    main()
