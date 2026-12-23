"""State containers. Money is int64 cents, goods are int64 milli-units."""
from __future__ import annotations

import hashlib

import numpy as np


class Workers:
    def __init__(self, n: int, n_occ: int, n_friends: int):
        self.n = n
        self.cash = np.zeros(n, np.int64)
        self.occ = np.full(n, -1, np.int64)          # current or intended occupation (= technology index)
        self.status = np.zeros(n, np.int8)           # 0 unemployed, 1 employed, 2 training
        self.employer = np.full(n, -1, np.int64)
        self.wage = np.zeros(n, np.int64)            # gross wage received last month
        self.income = np.zeros(n, np.int64)          # net income last month (wage/benefit/ubi)
        self.skill = np.zeros((n, n_occ), np.float64)
        self.region = np.zeros(n, np.int64)
        self.risk_aversion = np.zeros(n)
        self.price_sens = np.zeros(n)
        self.optimism = np.zeros(n)
        self.attention = np.zeros(n)
        self.res_wage = np.zeros(n, np.int64)
        self.w_ref = np.zeros(n)
        self.unemp_dur = np.zeros(n, np.int64)
        self.train_target = np.full(n, -1, np.int64)
        self.train_left = np.zeros(n, np.int64)
        self.aware = np.zeros((n, n_occ), bool)
        self.threat = np.zeros(n)
        self.risk_job = np.zeros(n)
        self.anxiety = np.zeros(n)
        self.friends = np.zeros((n, n_friends), np.int64)
        self.switches = np.zeros(n, np.int64)        # number of occupation changes (micro metric)
        # v0.4 enriched individual traits, life-cycle & behavioral state
        self.age = np.full(n, 35.0)                  # age in years
        self.dependents = np.zeros(n, np.int64)      # household dependents (0..3)
        self.tenure = np.zeros(n)                    # months in current occupation
        self.present_bias = np.full(n, 0.80)         # quasi-hyperbolic beta in (0.55..0.98)
        self.adaptability = np.full(n, 0.55)         # individual learning & adaptation plasticity
        self.habit_cons = np.zeros(n)                # accustomed monthly spending habit (cents)
        self.last_spend = np.zeros(n, np.int64)      # actual monthly consumption spend (cents)
        self.rel_deprivation = np.zeros(n)           # peer-comparison relative income gap [0..1]
        self.discouraged = np.zeros(n)               # unemployment scarring / discouragement [0..1]
        self.hired_via_ref = np.zeros(n, bool)       # hired via social-network friend referral
        self.pre_disp_wage = np.zeros(n, np.int64)   # wage prior to involuntary displacement
        self.displaced = np.zeros(n, bool)           # involuntarily displaced by layoff or firm exit


class Owners:
    def __init__(self, n: int):
        self.n = n
        self.cash = np.zeros(n, np.int64)
        self.income = np.zeros(n, np.int64)
        self.price_sens = np.zeros(n)
        self.risk_aversion = np.zeros(n)
        self.payback_max = np.zeros(n)
        self.region = np.zeros(n, np.int64)


class Firms:
    """Firm slot i belongs to owner i. Slots are reused after exit/entry."""

    def __init__(self, n: int, n_tech: int, n_peer: int):
        self.n = n
        self.alive = np.zeros(n, bool)
        self.tech = np.zeros(n, np.int64)
        self.region = np.zeros(n, np.int64)
        self.cash = np.zeros(n, np.int64)
        self.debt = np.zeros(n, np.int64)
        self.capital = np.zeros(n, np.int64)        # milli-units of capital-goods sector output
        self.inventory = np.zeros(n, np.int64)      # milli-units of own sector output
        self.input_stock = np.zeros(n, np.int64)    # milli-units of intermediate-sector output
        self.price = np.zeros(n, np.int64)          # cents per unit
        self.markup = np.zeros(n)
        self.wage_offer = np.zeros(n, np.int64)
        self.sales_ewma = np.zeros(n)
        self.sales_month = np.zeros(n, np.int64)
        self.revenue_month = np.zeros(n, np.int64)
        self.cost_month = np.zeros(n, np.int64)
        self.prod_month = np.zeros(n, np.int64)
        self.q_plan = np.zeros(n, np.int64)
        self.l_plan = np.zeros(n, np.int64)
        self.vacancies = np.zeros(n, np.int64)
        self.unfilled = np.zeros(n, np.int64)
        self.rejected = np.zeros(n, np.int64)
        self.fired = np.zeros(n, np.int64)
        self.layoff_rate = np.zeros(n)
        self.ramp_left = np.zeros(n, np.int64)
        self.distress = np.zeros(n, np.int64)
        self.loss_streak = np.zeros(n, np.int64)
        self.profit_month = np.zeros(n, np.int64)
        self.profit_ewma = np.zeros(n)
        self.short_pay = np.zeros(n, bool)
        self.peers = np.zeros((n, n_peer), np.int64)
        self.aware = np.zeros((n, n_tech), bool)
        self.tech_compat = np.ones((n, n_tech), dtype=np.float64)
        self.outlook = np.full(n, 0.5)
        self.rival = np.zeros(n)


class Bank:
    def __init__(self):
        self.equity = 0
        self.min_equity = 0        # paid-in capital floor retained by the bank
        self.loans = 0
        self.base_money = 0        # accounting constant: sum(cash) + equity - loans
        self.default_ewma = 0.0
        self.bad_debt_month = 0


class Government:
    def __init__(self):
        self.cash = 0


def state_hash(world) -> str:
    h = hashlib.sha256()
    for obj in (world.workers, world.owners, world.firms):
        for name in sorted(vars(obj)):
            v = getattr(obj, name)
            if isinstance(v, np.ndarray):
                h.update(name.encode())
                h.update(np.ascontiguousarray(v).tobytes())
    h.update(np.array([world.bank.equity, world.bank.loans, world.gov.cash, world.t], np.int64).tobytes())
    h.update(world.tech.ell.tobytes())
    h.update(world.tech.kappa.tobytes())
    return h.hexdigest()
