"""Monthly macro and micro metrics collection and DuckDB export."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np

from . import credit, perception


def gini(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    if len(x) == 0 or x.sum() <= 0:
        return 0.0
    s = np.sort(np.maximum(x, 0.0))
    n = len(s)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * (idx * s).sum()) / (n * s.sum()) - (n + 1.0) / n)


def collect(w, residuals: dict[str, int], s_hash: str) -> dict:
    W, O, F, T = w.workers, w.owners, w.firms, w.tech
    fl = w.flows
    emp = W.status == 1
    unemp = W.status == 0
    train = W.status == 2
    n_emp = int(emp.sum())
    n_unemp = int(unemp.sum())
    n_train = int(train.sum())

    row: dict = {
        "month": w.t,
        "config_hash": w.cfg_hash,
        "seed": w.seed,
        "state_hash": s_hash,
        "employed": n_emp,
        "unemployed": n_unemp,
        "training": n_train,
        "unemp_rate": n_unemp / max(1, n_emp + n_unemp),
    }

    if n_emp > 0:
        wages = W.wage[emp] / w.cents
        row["mean_wage"] = float(wages.mean())
        p10, p50, p90 = np.percentile(wages, [10, 50, 90])
        row["wage_p10"] = float(p10)
        row["wage_p50"] = float(p50)
        row["wage_p90"] = float(p90)
    else:
        row["mean_wage"] = row["wage_p10"] = row["wage_p50"] = row["wage_p90"] = 0.0

    all_inc = np.concatenate([W.income, O.income]).astype(np.float64)
    row["income_gini"] = gini(all_inc)

    # per-sector metrics
    cap_f = np.where(F.alive, F.capital / np.maximum(T.kappa[F.tech], 1e-12), 0.0)
    sec_cap = np.zeros(w.n_sectors)
    sec_out = np.zeros(w.n_sectors)
    for s, sname in enumerate(T.sector_names):
        ms = F.alive & (T.sector[F.tech] == s)
        sc = float(cap_f[ms].sum())
        so = float(F.prod_month[ms].sum())
        sec_cap[s] = sc
        sec_out[s] = so
        emp_s = int((emp & (T.sector[W.occ] == s)).sum())
        row[f"price_{sname}"] = float(w.price_index[s] / w.cents)
        row[f"output_{sname}"] = so / w.milli
        row[f"productivity_{sname}"] = (so / w.milli) / emp_s if emp_s > 0 else 0.0

    # per-technology / occupation metrics
    for k, tkey in enumerate(T.key):
        col = tkey.replace(".", "_")
        s = int(T.sector[k])
        mk = F.alive & (F.tech == k)
        row[f"pen_cap_{col}"] = float(cap_f[mk].sum() / sec_cap[s]) if sec_cap[s] > 0 else 0.0
        row[f"pen_out_{col}"] = float(F.prod_month[mk].sum() / sec_out[s]) if sec_out[s] > 0 else 0.0
        emp_k = emp & (W.occ == k)
        unemp_k = unemp & (W.occ == k)
        train_k = train & (W.train_target == k)
        ne, nu = int(emp_k.sum()), int(unemp_k.sum())
        row[f"emp_{col}"] = ne
        row[f"unemp_{col}"] = nu
        row[f"train_{col}"] = int(train_k.sum())
        row[f"unemp_rate_{col}"] = nu / max(1, ne + nu)
        row[f"wage_{col}"] = float(W.wage[emp_k].mean() / w.cents) if ne > 0 else 0.0
        row[f"firms_{col}"] = int(mk.sum())
        row[f"ell_{col}"] = float(T.ell[k])
        row[f"kappa_{col}"] = float(T.kappa[k])

    # firms, bank, gov
    row["firms_alive"] = int(F.alive.sum())
    row["entries"] = int(fl["entries"])
    row["exits"] = int(fl["exits"])
    row["adoptions"] = int(fl["adoptions"])
    row["bank_loans"] = float(w.bank.loans / w.cents)
    row["bank_equity"] = float(w.bank.equity / w.cents)
    row["bad_debt"] = float(w.bank.bad_debt_month / w.cents)
    row["effective_ltv"] = float(credit.effective_ltv(w))
    row["gov_cash"] = float(w.gov.cash / w.cents)

    # micro behavior & emotion metrics (for micro validation in M2+)
    row["mean_anxiety"] = float(W.anxiety.mean())
    row["mean_threat"] = float(W.threat.mean())
    row["mean_risk_job"] = float(W.risk_job.mean())
    row["resistance_mean"] = float(w.resistance.mean())
    row["online_share"] = float(perception.internet_reach(w))
    row["worker_saving_rate"] = 1.0 - fl["worker_spend"] / max(1, fl["worker_income"])
    row["saving_rate_hi_anx"] = (1.0 - fl["spend_hi_anx"] / fl["inc_hi_anx"]) if fl["inc_hi_anx"] > 0 else np.nan
    row["saving_rate_lo_anx"] = (1.0 - fl["spend_lo_anx"] / fl["inc_lo_anx"]) if fl["inc_lo_anx"] > 0 else np.nan
    row["retrain_starts"] = int(fl["retrain_starts"])
    row["retrain_done"] = int(fl["retrain_done"])
    row["total_switches"] = int(W.switches.sum())
    row["hires"] = int(fl["hires"])
    # v0.4 micro-human realism telemetry (100% directly measured on individual workers)
    row["hires_referral"] = int(fl["hires_referral"])
    row["referral_share"] = (fl["hires_referral"] / fl["hires"]) if fl["hires"] > 0 else np.nan
    row["mpc_q1"] = (fl["spend_q1"] / fl["inc_q1"]) if fl["inc_q1"] > 0 else np.nan
    row["mpc_q4"] = (fl["spend_q4"] / fl["inc_q4"]) if fl["inc_q4"] > 0 else np.nan
    row["pool_short_u"] = int(fl["pool_short_u"])
    row["pool_long_u"] = int(fl["pool_long_u"])
    row["hires_short_u"] = int(fl["hires_short_u"])
    row["hires_long_u"] = int(fl["hires_long_u"])
    row["switches_young"] = int(fl["switches_young"])
    row["switches_old"] = int(fl["switches_old"])
    row["pop_young"] = int((W.age < 35.0).sum())
    row["pop_old"] = int((W.age >= 45.0).sum())
    row["switches_low_ten"] = int(fl["switches_low_ten"])
    row["switches_high_ten"] = int(fl["switches_high_ten"])
    row["pop_low_ten"] = int((W.tenure < 36.0).sum())
    row["pop_high_ten"] = int((W.tenure >= 96.0).sum())
    row["disp_reemp_count"] = int(fl["disp_reemp_count"])
    row["disp_wage_ratio_sum"] = float(fl["disp_wage_ratio_sum"])
    row["mean_rel_dep"] = float(W.rel_deprivation.mean())
    row["mean_age"] = float(W.age.mean())
    below_peer = emp & (W.rel_deprivation > 0.08)
    above_peer = emp & (W.rel_deprivation <= 0.0)
    row["anx_below_peer"] = float(W.anxiety[below_peer].mean()) if below_peer.any() else np.nan
    row["anx_above_peer"] = float(W.anxiety[above_peer].mean()) if above_peer.any() else np.nan
    from . import households as _hh
    p_ojs_cur = _hh.search_prob(w)
    row["ojs_below_peer"] = float(p_ojs_cur[below_peer].mean()) if below_peer.any() else np.nan
    row["ojs_above_peer"] = float(p_ojs_cur[above_peer].mean()) if above_peer.any() else np.nan

    for k in ("res_money", "res_loans", "res_goods_max", "res_capital", "res_labor"):
        row[k] = int(residuals[k])
    return row


def save_duckdb(path: str | Path, world) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    try:
        rows = world.metrics
        if rows:
            cols = list(rows[0].keys())
            defs = []
            for c in cols:
                v = rows[0][c]
                if isinstance(v, str):
                    t = "VARCHAR"
                elif isinstance(v, (int, np.integer)):
                    t = "BIGINT"
                else:
                    t = "DOUBLE"
                defs.append(f'"{c}" {t}')
            con.execute(f"CREATE TABLE metrics ({', '.join(defs)})")
            placeholders = ", ".join(["?"] * len(cols))
            vals = [[None if (isinstance(r[c], float) and np.isnan(r[c])) else r[c] for c in cols] for r in rows]
            con.executemany(f"INSERT INTO metrics VALUES ({placeholders})", vals)
        con.execute("CREATE TABLE run_meta (config_hash VARCHAR, seed BIGINT, months BIGINT, config_json VARCHAR)")
        con.execute("INSERT INTO run_meta VALUES (?, ?, ?, ?)",
                    [world.cfg_hash, world.seed, world.t, json.dumps(world.cfg, sort_keys=True, ensure_ascii=False)])
    finally:
        con.close()
    return path
