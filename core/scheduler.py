"""Monthly simulation loop tying all steps together."""
from __future__ import annotations

import numpy as np

from . import finance, firms, households, ledger, metrics, markets, perception
from .config import load_config
from .policy import current_policy
from .state import state_hash
from .world import World, snapshot_stocks


def _reset_flows(w: World) -> dict:
    return {
        "produced": np.zeros(w.n_sectors, np.int64),
        "consumed": np.zeros(w.n_sectors, np.int64),
        "sold_invest": np.zeros(w.n_sectors, np.int64),
        "sold_intermediate": np.zeros(w.n_sectors, np.int64),
        "goods_writeoff": np.zeros(w.n_sectors, np.int64),
        "input_used": 0,
        "invested": 0,
        "depreciated": 0,
        "capital_writeoff": 0,
        "new_loans": 0,
        "adoptions": 0,
        "entries": 0,
        "exits": 0,
        "hires": 0,
        "hires_referral": 0,
        "pool_short_u": 0,
        "pool_long_u": 0,
        "hires_short_u": 0,
        "hires_long_u": 0,
        "switches_young": 0,
        "switches_old": 0,
        "switches_low_ten": 0,
        "switches_high_ten": 0,
        "disp_reemp_count": 0,
        "disp_wage_ratio_sum": 0.0,
        "retrain_starts": 0,
        "retrain_done": 0,
        "worker_spend": 0,
        "worker_income": 0,
        "spend_hi_anx": 0,
        "inc_hi_anx": 0,
        "spend_lo_anx": 0,
        "inc_lo_anx": 0,
        "spend_q1": 0,
        "inc_q1": 0,
        "spend_q4": 0,
        "inc_q4": 0,
    }


def step(w: World) -> dict:
    w.t += 1
    pol = current_policy(w.cfg, w.t)

    # Step 0: perception, emotion & collective resistance (reads prior month outcomes)
    perception.update_workers(w)
    perception.update_owners(w)
    households.update_resistance(w)

    # Reset monthly accumulators after perception has read prior-month sales/costs
    F = w.firms
    F.sales_month[:] = 0
    F.revenue_month[:] = 0
    F.cost_month[:] = 0
    F.prod_month[:] = 0
    w.bank.bad_debt_month = 0
    w.flows = _reset_flows(w)

    # Step 1: technology performance & cost update
    w.tech.update(w.t)

    # Step 2: firm adoption & capacity investment
    firms.adopt_and_invest(w, pol)

    # Step 3: production planning, pricing, firing, hiring, production
    firms.plan(w, pol)
    markets.fire_excess(w)
    markets.labor_market(w, households.search_prob(w))
    firms.produce(w)

    # Step 4: wages, transfers & goods market clearing
    finance.pay_wages_and_transfers(w, pol)
    households.consume(w)

    # Step 5: worker skill/res_wage/retraining, firm expectations & wage adjustment
    households.update_workers_post(w, pol)
    firms.update_expectations(w)
    firms.adjust_wages(w, pol)

    # Step 6: interest, dividends, depreciation, bankruptcy, entry
    finance.bank_and_dividends(w, pol)
    finance.depreciate(w)
    finance.bankruptcy(w)
    finance.entry(w, pol)

    # Step 7: ledger verification, state hash & metrics
    residuals = ledger.check(w)
    w.prev = snapshot_stocks(w)
    s_hash = state_hash(w)
    row = metrics.collect(w, residuals, s_hash)
    w.metrics.append(row)
    w.hashes.append(s_hash)
    return row


def run(cfg_or_path, seed: int = 42, months: int | None = None,
        overrides: dict | None = None) -> World:
    cfg = cfg_or_path if isinstance(cfg_or_path, dict) else load_config(cfg_or_path, overrides)
    if isinstance(cfg_or_path, dict) and overrides:
        from .config import deep_merge, validate
        cfg = deep_merge(cfg, overrides)
        validate(cfg)
    w = World(cfg, seed)
    n = int(cfg["run"]["months"]) if months is None else int(months)
    for _ in range(n):
        step(w)
    return w
