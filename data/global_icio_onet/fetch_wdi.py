"""Fetch official World Bank WDI (2022-2023) structural indicators for the M4 global grid.

Zero fabricated numbers: every value comes verbatim from https://api.worldbank.org/v2
with its exact WDI indicator code and observation year; missing entries remain empty.
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
COUNTRIES = ["USA", "CHN", "DEU", "JPN", "GBR", "FRA", "IND", "KOR", "CAN", "BRA", "AUS", "MEX", "WLD"]
INDICATORS = {
    "gdp_usd": "NY.GDP.MKTP.CD",
    "labor_force": "SL.TLF.TOTL.IN",
    "emp_agr_pct": "SL.AGR.EMPL.ZS",
    "emp_ind_pct": "SL.IND.EMPL.ZS",
    "emp_srv_pct": "SL.SRV.EMPL.ZS",
    "va_agr_pct": "NV.AGR.TOTL.ZS",
    "va_ind_pct": "NV.IND.TOTL.ZS",
    "va_mfg_pct": "NV.IND.MANF.ZS",
    "va_srv_pct": "NV.SRV.TOTL.ZS",
    "exp_gdp_pct": "NE.EXP.GNFS.ZS",
    "imp_gdp_pct": "NE.IMP.GNFS.ZS",
    "net_users_pct": "IT.NET.USER.ZS",
}


def _fetch_one(col_ind: tuple[str, str]) -> tuple[str, dict[str, tuple[int, float]]]:
    col, ind = col_ind
    c_str = ";".join(COUNTRIES)
    url = f"https://api.worldbank.org/v2/country/{c_str}/indicator/{ind}?date=2021:2023&format=json&per_page=100"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            by_c: dict[str, tuple[int, float]] = {}
            for r in payload[1] or []:
                iso = r.get("countryiso3code")
                val = r.get("value")
                yr = int(r.get("date", 0))
                if iso in COUNTRIES and val is not None:
                    if iso not in by_c or yr > by_c[iso][0]:
                        by_c[iso] = (yr, float(val))
            return col, by_c
        except Exception:
            if attempt == 2:
                raise
    return col, {}


def main() -> None:
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = dict(ex.map(_fetch_one, INDICATORS.items()))

    rows = []
    for iso in COUNTRIES:
        row: dict = {"iso3": iso}
        for col in INDICATORS:
            if iso in results[col]:
                yr, val = results[col][iso]
                row[col] = round(val, 4) if col not in ("gdp_usd", "labor_force") else round(val, 1)
                row[f"{col}_yr"] = yr
            else:
                row[col] = None
                row[f"{col}_yr"] = None
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "countries_wdi_2023.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    print(df[["iso3", "gdp_usd", "labor_force", "emp_agr_pct", "emp_ind_pct", "emp_srv_pct", "va_mfg_pct", "exp_gdp_pct", "net_users_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
