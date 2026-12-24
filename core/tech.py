"""Technology table: performance and cost dynamics shared by every scenario."""
from __future__ import annotations

import numpy as np


class TechTable:
    def __init__(self, cfg: dict):
        techs = cfg["technologies"]
        self.sector_names = list(cfg["sectors"].keys())
        self.n = len(techs)
        self.key = [f'{t["sector"]}.{t["key"]}' for t in techs]
        self.index = {k: i for i, k in enumerate(self.key)}
        self.sector = np.array([self.sector_names.index(t["sector"]) for t in techs], np.int64)

        def col(name):
            return np.array([float(t[name]) for t in techs])

        self.theta = col("theta")
        self.q = col("q")
        self.kappa0 = col("kappa")
        self.m = col("m")
        self.g_perf = col("g_perf")
        self.g_cost = col("g_cost")
        self.b_learn = col("b_learn")
        self.learn_c0 = col("learn_c0")
        self.self_iter = col("self_iter")
        self.train_months = np.array([int(t["train_months"]) for t in techs], np.int64)
        self.org_months = np.array([int(t["org_months"]) for t in techs], np.int64)
        self.entry_skill = col("entry_skill")
        self.available_from = np.array([int(t["available_from"]) for t in techs], np.int64)

        self.ell_base = np.array([float(cfg["sectors"][self.sector_names[s]]["labor_per_unit"]) for s in self.sector])
        self.ell0 = self.ell_base * (1.0 - self.theta) / self.q
        self.ell = self.ell0.copy()
        self.kappa = self.kappa0.copy()
        self.perf_index = np.ones(self.n)
        self.cum_install = np.zeros(self.n)   # cumulative gross capacity installed (milli-units/month)

        # task-replacement gap: share of occupation o's tasks that technology k can take over
        same = self.sector[:, None] == self.sector[None, :]
        self.theta_gap = np.where(same, np.maximum(0.0, self.theta[None, :] - self.theta[:, None]), 0.0)

    def available(self, t: int) -> np.ndarray:
        return t >= self.available_from

    def update(self, t: int) -> None:
        avail = self.available(t)
        rate = np.minimum(0.12, self.g_perf + self.self_iter * np.log(np.maximum(self.perf_index, 1.0)))
        self.perf_index = np.where(avail, np.minimum(250.0, self.perf_index * (1.0 + rate)), self.perf_index)
        self.ell = self.ell0 / self.perf_index
        age = np.maximum(0, t - self.available_from)
        learn = ((self.cum_install + self.learn_c0) / self.learn_c0) ** (-self.b_learn)
        self.kappa = self.kappa0 * (1.0 - self.g_cost) ** age * learn
