"""World container and initial-state construction (all magnitudes from config)."""
from __future__ import annotations

import numpy as np

from .config import config_hash
from .rng import Rng
from .state import Bank, Firms, Government, Owners, Workers
from .tech import TechTable


class World:
    def __init__(self, cfg: dict, seed: int):
        self.cfg = cfg
        self.seed = int(seed)
        self.cfg_hash = config_hash(cfg)
        self.rng = Rng(seed)
        self.t = 0
        self.tech = TechTable(cfg)
        self.n_sectors = len(self.tech.sector_names)
        self.n_regions = int(cfg["scale"]["regions"])
        self.cap_sector = self.tech.sector_names.index(cfg["capital_goods_sector"])
        self.int_sector = self.tech.sector_names.index(cfg["intermediate_sector"])
        self.cents = int(cfg["units"]["cents_per_currency"])
        self.milli = int(cfg["units"]["milli_per_unit"])
        n_w = int(cfg["scale"]["workers"])
        n_o = int(cfg["scale"]["owners"])
        self.workers = Workers(n_w, self.tech.n, int(cfg["behavior"]["n_friends"]))
        self.owners = Owners(n_o)
        self.firms = Firms(n_o, self.tech.n, int(cfg["firm"]["n_peer"]))
        self.bank = Bank()
        self.gov = Government()
        self.price_index = np.zeros(self.n_sectors)
        self.price_ref = np.zeros(self.n_sectors)
        self.resistance = np.zeros(self.n_regions)
        self.flows: dict = {}
        self.prev: dict = {}
        self.metrics: list[dict] = []
        self.hashes: list[str] = []
        _initialize(self)


def _beta(rng, ab, n):
    return rng.beta(float(ab[0]), float(ab[1]), n)


def _initialize(w: World) -> None:
    cfg = w.cfg
    rng = w.rng["init"]
    T, W, O, F = w.tech, w.workers, w.owners, w.firms
    ini, fc, hc, bc = cfg["initial"], cfg["firm"], cfg["households"], cfg["behavior"]
    wage0 = int(round(float(ini["wage"]) * w.cents))
    w.wage0 = wage0
    R = w.n_regions

    # ---------- workers ----------
    W.region[:] = rng.integers(0, R, W.n)
    keys = list(ini["occupation_shares"].keys())
    shares = np.array([ini["occupation_shares"][k] for k in keys])
    probs = np.append(shares, 1.0 - shares.sum())
    pick = rng.choice(len(probs), size=W.n, p=probs)
    occ_idx = np.array([T.index[k] for k in keys] + [-1])
    W.occ[:] = occ_idx[pick]
    W.skill[:] = 0.0
    sk = _beta(rng, ini["skill_beta"], W.n)
    has = W.occ >= 0
    W.skill[np.where(has)[0], W.occ[has]] = sk[has]
    unemployed_no_occ = ~has
    # unemployed without occupation get a random previous occupation among configured ones
    W.occ[unemployed_no_occ] = occ_idx[rng.integers(0, len(keys), unemployed_no_occ.sum())]
    W.skill[np.where(unemployed_no_occ)[0], W.occ[unemployed_no_occ]] = sk[unemployed_no_occ]
    W.risk_aversion[:] = rng.beta(2.0, 2.0, W.n)
    W.price_sens[:] = float(hc["price_sens_median"]) * np.exp(float(hc["price_sens_sigma"]) * rng.standard_normal(W.n))
    W.optimism[:] = _beta(rng, bc["optimism_beta"], W.n)
    W.attention[:] = _beta(rng, bc["attention_beta"], W.n)
    W.cash[:] = (wage0 * float(ini["worker_cash_months"]) * rng.lognormal(0.0, 0.5, W.n)).astype(np.int64)
    W.w_ref[:] = wage0
    W.res_wage[:] = int(wage0 * float(hc["res_ratio"]))
    # Enriched individual life-cycle & psychological traits (purely generic distributions)
    W.age[:] = rng.uniform(18.0, 62.0, W.n)
    dep_lam = 0.20 + 1.55 * np.exp(-((W.age - 38.0) / 11.5) ** 2)
    W.dependents[:] = np.clip(rng.poisson(dep_lam), 0, 3).astype(np.int64)
    W.tenure[:] = np.maximum(0.0, (W.age - 18.0) * 12.0 * rng.beta(1.4, 2.6, W.n))
    pb_ab = bc.get("present_bias_beta", [4.0, 3.5])
    W.present_bias[:] = np.clip(0.55 + 0.43 * _beta(rng, pb_ab, W.n), 0.55, 0.98)
    ad_ab = bc.get("adaptability_beta", [3.0, 3.0])
    W.adaptability[:] = np.clip(0.15 + 0.85 * _beta(rng, ad_ab, W.n), 0.15, 1.0)
    init_spend = int(round(wage0 * float(hc["c_inc"])))
    W.habit_cons[:] = float(init_spend)
    W.last_spend[:] = init_spend
    for k in range(T.n):
        W.aware[:, k] = T.available_from[k] <= 0

    # friends: mostly same region
    by_region = [np.where(W.region == r)[0] for r in range(R)]
    nf = W.friends.shape[1]
    local = rng.random((W.n, nf)) < float(bc["p_local_friend"])
    glob = rng.integers(0, W.n, (W.n, nf))
    u = rng.random((W.n, nf))
    for r in range(R):
        members = by_region[r]
        idx = np.where(W.region == r)[0]
        loc_pick = members[(u[idx] * len(members)).astype(np.int64)]
        W.friends[idx] = np.where(local[idx], loc_pick, glob[idx])
    self_link = W.friends == np.arange(W.n)[:, None]
    W.friends[self_link] = (W.friends[self_link] + 1) % W.n

    # ---------- owners & firms ----------
    O.region[:] = rng.integers(0, R, O.n)
    F.region[:] = O.region
    O.price_sens[:] = float(hc["price_sens_median"]) * np.exp(float(hc["price_sens_sigma"]) * rng.standard_normal(O.n))
    O.risk_aversion[:] = rng.beta(2.0, 2.0, O.n)
    O.payback_max[:] = float(fc["payback_median"]) * np.exp(float(fc["payback_sigma"]) * rng.standard_normal(O.n)) * (1.5 - O.risk_aversion)
    O.cash[:] = (wage0 * float(ini["owner_cash_months"]) * rng.lognormal(0.0, 0.7, O.n)).astype(np.int64)
    F.peers[:] = rng.integers(0, F.n, F.peers.shape)
    for k in range(T.n):
        F.aware[:, k] = T.available_from[k] <= 0
    # Suri (2011, Econometrica) / David (1969): heterogeneous firm-specific comparative advantage
    fit_sigma = float(fc.get("firm_return_sigma", 0.0))
    F.tech_compat[:] = 1.0
    if fit_sigma > 0.0:
        for k in range(T.n):
            if T.available_from[k] > 0:
                F.tech_compat[:, k] = np.clip(rng.lognormal(0.0, fit_sigma, F.n), 0.25, 2.50)

    slot = 0
    for key, count in ini["firms"].items():
        k = T.index[key]
        F.alive[slot:slot + count] = True
        F.tech[slot:slot + count] = k
        slot += count

    # assign employed workers to firms of their occupation, preferring the same region
    employed = np.zeros(W.n, bool)
    employed[has] = True
    for k in range(T.n):
        fk = np.where(F.alive & (F.tech == k))[0]
        if len(fk) == 0:
            employed[(W.occ == k) & employed] = False
            continue
        wk = np.where(employed & (W.occ == k))[0]
        for r in range(R):
            fr = fk[F.region[fk] == r]
            pool = fr if len(fr) else fk
            wr = wk[W.region[wk] == r]
            W.employer[wr] = pool[rng.integers(0, len(pool), len(wr))]
    W.status[:] = np.where(employed, 1, 0)
    W.employer[~employed] = -1

    F.wage_offer[F.alive] = (wage0 * (1.0 + 0.02 * rng.standard_normal(F.alive.sum()))).astype(np.int64)
    W.wage[employed] = F.wage_offer[W.employer[employed]]
    W.income[:] = W.wage
    F.markup[F.alive] = float(ini["markup"])

    # productive capacity matching current labour
    eff = np.bincount(W.employer[employed], weights=W.skill[employed, W.occ[employed]], minlength=F.n)
    out = eff * w.milli / T.ell[F.tech]                       # milli-units / month
    F.sales_ewma[:] = np.where(F.alive, out, 0.0)
    F.sales_month[:] = np.where(F.alive, np.round(out), 0).astype(np.int64)
    F.inventory[:] = np.where(F.alive, out * float(fc["inv_target"]), 0).astype(np.int64)
    slack = 1.0 + float(ini["capacity_slack"])
    F.capital[:] = np.where(F.alive, out * (1 + float(fc["inv_target"])) * slack * T.kappa[F.tech], 0).astype(np.int64)

    # prices: capital-goods price solves p = (1+mu)(a + b p)
    r_dep = float(cfg["bank"]["r_loan"]) + float(fc["depreciation"])
    hbar = 0.7
    mu = float(ini["markup"])
    s_cap = w.cap_sector
    kB = [k for k in range(T.n) if T.sector[k] == s_cap and T.available_from[k] <= 0][0]
    a = wage0 * T.ell[kB] / hbar
    b = r_dep * T.kappa[kB]
    p_cap = (1 + mu) * a / (1 - (1 + mu) * b)
    w.price_index[:] = p_cap
    hb = np.where(eff > 0, eff / np.maximum(1, np.bincount(W.employer[employed], minlength=F.n)), hbar)
    unit = F.wage_offer * T.ell[F.tech] / hb + p_cap * T.m[F.tech] + r_dep * p_cap * T.kappa[F.tech]
    F.price[:] = np.where(F.alive, np.maximum(1, np.round((1 + mu) * unit)), 0).astype(np.int64)
    for s in range(w.n_sectors):
        ms = F.alive & (T.sector[F.tech] == s)
        w.price_index[s] = np.average(F.price[ms], weights=np.maximum(1.0, F.sales_ewma[ms])) if ms.any() else p_cap
    w.price_ref[:] = w.price_index

    # balance sheets
    wage_bill = np.bincount(W.employer[employed], weights=W.wage[employed].astype(float), minlength=F.n)
    F.cash[:] = np.where(F.alive, wage_bill * float(ini["firm_cash_months"]), 0).astype(np.int64)
    cap_value = F.capital * w.price_index[s_cap] / w.milli
    F.debt[:] = np.where(F.alive, cap_value * float(ini["firm_debt_to_capital"]), 0).astype(np.int64)
    w.bank.loans = int(F.debt.sum())
    w.bank.equity = int(w.bank.loans * float(ini["bank_equity_to_loans"]))
    w.bank.min_equity = w.bank.equity
    w.gov.cash = int(wage0 * W.n * float(ini["gov_cash_months"]))
    w.bank.base_money = total_cash(w) + w.bank.equity - w.bank.loans
    for k in range(T.n):
        T.cum_install[k] = float((F.capital[F.alive & (F.tech == k)] / max(T.kappa[k], 1e-12)).sum())
    # connect initial alive firms mostly with same-sector peers
    for s in range(w.n_sectors):
        sec_f = np.where(F.alive & (T.sector[F.tech] == s))[0]
        if len(sec_f) > 1:
            F.peers[sec_f] = sec_f[rng.integers(0, len(sec_f), (len(sec_f), F.peers.shape[1]))]
    w.prev = snapshot_stocks(w)


def total_cash(w: World) -> int:
    return int(w.workers.cash.sum()) + int(w.owners.cash.sum()) + int(w.firms.cash.sum()) + int(w.gov.cash)


def snapshot_stocks(w: World) -> dict:
    F, T = w.firms, w.tech
    inv = np.zeros(w.n_sectors, np.int64)
    for s in range(w.n_sectors):
        inv[s] = int(F.inventory[T.sector[F.tech] == s].sum())
    inv[w.int_sector] += int(F.input_stock.sum())
    return {"inventory": inv, "capital": int(F.capital.sum())}
