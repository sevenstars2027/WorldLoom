"""Perception, beliefs and emotion of individuals.

Individuals never read global truth directly: they see their own wage, their
friends, their region and the prices they pay. Which occupation feels threatened
by which technology follows only from technology attributes (theta gaps).
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def regional_tech_share(w) -> np.ndarray:
    """[region, tech] share of sector capacity using each technology (locally observable)."""
    F, T = w.firms, w.tech
    R = w.n_regions
    cap = np.where(F.alive, F.capital / np.maximum(T.kappa[F.tech], 1e-12), 0.0)
    m = np.zeros((R, T.n))
    np.add.at(m, (F.region, F.tech), cap)
    sec_tot = np.zeros((R, w.n_sectors))
    for s in range(w.n_sectors):
        sec_tot[:, s] = m[:, T.sector == s].sum(axis=1)
    return m / np.maximum(sec_tot[:, T.sector], 1e-12)


def global_tech_share(w) -> np.ndarray:
    """[tech] economy-wide share of sector capacity (visible through broadcast/network media)."""
    F, T = w.firms, w.tech
    cap = np.where(F.alive, F.capital / np.maximum(T.kappa[F.tech], 1e-12), 0.0)
    m = np.zeros(T.n)
    np.add.at(m, F.tech, cap)
    sec_tot = np.zeros(w.n_sectors)
    for s in range(w.n_sectors):
        sec_tot[s] = m[T.sector == s].sum()
    return m / np.maximum(sec_tot[T.sector], 1e-12)


def internet_reach(w) -> float:
    """Current share of population connected to the algorithmic network opinion channel."""
    inet = w.cfg["channels"].get("internet", {})
    if not inet.get("enabled", False):
        return 0.0
    avail = int(inet.get("available_from", 0))
    if w.t < avail:
        return 0.0
    r0 = float(inet.get("reach_start", inet.get("reach", 0.0)))
    r1 = float(inet.get("reach_end", inet.get("reach", r0)))
    ramp = int(inet.get("ramp_months", 0))
    if ramp <= 0:
        return float(np.clip(r1, 0.0, 1.0))
    frac = min(1.0, max(0.0, (w.t - avail) / ramp))
    return float(np.clip(r0 + (r1 - r0) * frac, 0.0, 1.0))


def update_workers(w) -> None:
    W, F, T = w.workers, w.firms, w.tech
    bc, ch = w.cfg["behavior"], w.cfg["channels"]
    rng = w.rng["perception"]
    avail = T.available(w.t)
    wom, media = ch["word_of_mouth"], ch["mass_media"]
    inet = ch.get("internet", {})
    inet_on = bool(inet.get("enabled", False))
    reach_net = internet_reach(w)
    online = np.zeros(W.n, bool)
    if inet_on and reach_net > 0.0:
        if reach_net >= 1.0:
            online[:] = True
        else:
            online = W.attention >= float(np.quantile(W.attention, 1.0 - reach_net))
    p_wom = float(wom["p_fact"]) if wom.get("enabled") else 0.0
    p_media = float(media["p_fact"]) * float(media["reach"]) if media.get("enabled") else 0.0
    p_inet_base = float(inet.get("p_fact", 0.0)) * reach_net if (inet_on and reach_net > 0.0) else 0.0
    g_share = global_tech_share(w) if (inet_on and reach_net > 0.0) else None

    # (a) awareness of technologies
    emp = W.status == 1
    for k in range(T.n):
        draw = rng.random(W.n)
        if not avail[k]:
            continue
        n_aware = W.aware[W.friends, k].sum(axis=1)
        p = 1.0 - (1.0 - p_media) * (1.0 - p_wom) ** n_aware
        if p_inet_base > 0.0:
            p_net = np.minimum(0.95, p_inet_base * (1.0 + float(inet.get("algo_amp", 0.0)) * g_share[k]))
            p = np.where(online, 1.0 - (1.0 - p) * (1.0 - p_net), p)
        direct = emp & (F.tech[np.maximum(W.employer, 0)] == k)
        W.aware[:, k] |= direct | (draw < p)

    # (b) perceived technological threat for one's own occupation
    share = regional_tech_share(w)
    price_drop = np.maximum(0.0, (w.price_ref - w.price_index) / np.maximum(w.price_ref, 1e-12))
    gap = T.theta_gap[W.occ]                                  # [n, tech]
    vis = share[W.region]                                     # [n, tech]
    if inet_on and reach_net > 0.0 and online.any():
        # Online users also see economy-wide adoption headlines and distortion/exaggeration
        vis = np.where(online[:, None], np.maximum(vis, g_share[None, :]), vis)
    signal = float(bc["alpha_vis"]) * vis + float(bc["alpha_price"]) * price_drop[T.sector][None, :]
    if inet_on and reach_net > 0.0 and online.any():
        dist = float(inet.get("distortion", 0.0))
        if dist > 0.0:
            signal = np.where(online[:, None], signal * (1.0 + dist), signal)
    W.threat[:] = np.clip(W.attention * (W.aware * gap * signal).sum(axis=1), 0.0, 1.0)

    # (c) subjective job-loss risk
    fr_unemp = (W.status[W.friends] == 0).mean(axis=1)
    layoff = np.where(emp, F.layoff_rate[np.maximum(W.employer, 0)], 0.0)
    raw = np.clip(fr_unemp + layoff + float(bc["alpha_threat"]) * W.threat, 0.0, 1.0)
    psi = float(bc["psi_risk"])
    W.risk_job[:] = (1 - psi) * W.risk_job + psi * raw * (1.0 - W.optimism)

    # (d) asymmetric reference-wage adaptation, peer relative deprivation & consumption habit
    ref = np.maximum(W.w_ref, 1.0)
    loss = float(bc["loss_aversion"]) * np.maximum(0.0, (ref - W.income) / ref)
    loss = np.minimum(loss, float(bc["loss_aversion"]))
    wr = float(bc["ref_wage_speed"])
    wr_up = float(bc.get("ref_wage_up", wr * 2.0))
    wr_dn = float(bc.get("ref_wage_down", wr * 0.45))
    wr_eff = np.where(W.wage >= W.w_ref, wr_up, wr_dn)
    W.w_ref[:] = np.where(emp, (1.0 - wr_eff) * W.w_ref + wr_eff * W.wage, W.w_ref)

    # Peer relative deprivation: compare own income to currently employed friends' mean wage
    fr_emp = W.status[W.friends] == 1
    fr_cnt = fr_emp.sum(axis=1)
    fr_w_sum = np.where(fr_emp, W.wage[W.friends].astype(np.float64), 0.0).sum(axis=1)
    peer_w = np.where(fr_cnt > 0, fr_w_sum / np.maximum(fr_cnt, 1), ref)
    W.rel_deprivation[:] = np.clip((peer_w - W.income) / np.maximum(peer_w, 1.0), 0.0, 1.0)

    # Consumption habit shortfall & slow habit update
    hab = np.maximum(W.habit_cons, 1.0)
    habit_loss = np.clip((hab - W.last_spend) / hab, 0.0, 1.0)
    hab_spd = float(bc.get("habit_speed", 0.06))
    W.habit_cons[:] = np.maximum(1.0, (1.0 - hab_spd) * W.habit_cons + hab_spd * W.last_spend)

    # Unemployment duration discouragement / scarring
    disc_rate = float(bc.get("discourage_rate", 0.07))
    W.discouraged[:] = np.where(
        W.status == 0,
        1.0 - np.exp(-disc_rate * W.unemp_dur),
        W.discouraged * 0.70,
    )

    # (e) anxiety with family-scaled cash buffer & social contagion through channels
    dep_buf = float(bc.get("dep_buffer_weight", 0.35))
    target_buf = float(bc["buffer_months"]) * (1.0 + dep_buf * W.dependents) * ref
    buffer_gap = np.clip(1.0 - W.cash / np.maximum(target_buf, 1.0), 0.0, 1.0)
    contagion = np.zeros(W.n)
    if wom.get("enabled"):
        contagion += float(wom["w_emotion"]) * W.anxiety[W.friends].mean(axis=1)
    if media.get("enabled"):
        reg_mean = np.bincount(W.region, weights=W.anxiety, minlength=w.n_regions) / np.maximum(
            1, np.bincount(W.region, minlength=w.n_regions))
        contagion += (float(media["w_emotion"]) * float(media["reach"]) * float(media["amplification"])
                      * reg_mean[W.region])
    if inet_on and reach_net > 0.0 and online.any():
        # Algorithmic feed amplifies high-anxiety posts + occupational echo chamber
        algo_amp = float(inet.get("algo_amp", 1.0))
        echo = float(inet.get("echo_strength", 0.5))
        w_emo = float(inet.get("w_emotion", 0.5))
        post_w = 1.0 + algo_amp * W.anxiety[online]
        viral_anx = float(np.sum(W.anxiety[online] * post_w) / np.maximum(np.sum(post_w), 1e-12))
        occ_sum = np.bincount(W.occ[online], weights=W.anxiety[online], minlength=T.n)
        occ_cnt = np.bincount(W.occ[online], minlength=T.n)
        occ_anx = np.where(occ_cnt > 0, occ_sum / np.maximum(occ_cnt, 1), viral_anx)
        feed_anx = echo * occ_anx[W.occ] + (1.0 - echo) * viral_anx
        contagion += np.where(online, w_emo * feed_anx, 0.0)
    x = (float(bc["a_risk"]) * W.risk_job
         + float(bc["a_loss"]) * loss / float(bc["loss_aversion"])
         + float(bc["a_buffer"]) * buffer_gap
         + float(bc["a_contagion"]) * contagion
         + float(bc.get("a_rel_dep", 1.1)) * W.rel_deprivation
         + float(bc.get("a_habit", 0.65)) * habit_loss
         + float(bc.get("a_discourage", 0.70)) * W.discouraged
         - float(bc["a0"]))
    pa = float(bc["psi_anxiety"])
    W.anxiety[:] = (1 - pa) * W.anxiety + pa * _sigmoid(x)
    prs = float(bc["price_ref_speed"])
    w.price_ref[:] = (1 - prs) * w.price_ref + prs * w.price_index


def update_owners(w) -> None:
    """Owners learn about technologies through peers and local visibility; sense rivals."""
    F, T = w.firms, w.tech
    ch = w.cfg["channels"]
    fc = w.cfg["firm"]
    rng = w.rng["perception"]
    avail = T.available(w.t)
    wom, media = ch["word_of_mouth"], ch["mass_media"]
    inet = ch.get("internet", {})
    reach_net = internet_reach(w)
    p_wom = float(wom["p_fact"]) if wom.get("enabled") else 0.0
    p_media = float(media["p_fact"]) * float(media["reach"]) if media.get("enabled") else 0.0
    p_inet = float(inet.get("p_fact", 0.0)) * reach_net if (inet.get("enabled") and reach_net > 0.0) else 0.0
    share = regional_tech_share(w)
    peer_alive = F.alive[F.peers]
    for k in range(T.n):
        draw = rng.random(F.n)
        if not avail[k]:
            continue
        n_users = (peer_alive & (F.tech[F.peers] == k)).sum(axis=1)
        p = 1.0 - (1.0 - p_media) * (1.0 - p_inet) * (1.0 - p_wom) ** n_users * (1.0 - share[F.region, k] * p_wom * 4)
        F.aware[:, k] |= (draw < p) | (F.alive & (F.tech == k))

    # rival pressure: share of same-sector regional rivals that sell clearly cheaper with another technology
    F.rival[:] = 0.0
    alive = np.where(F.alive)[0]
    sec = T.sector[F.tech[alive]]
    for r in range(w.n_regions):
        for s in range(w.n_sectors):
            grp = alive[(F.region[alive] == r) & (sec == s)]
            if len(grp) < 2:
                continue
            p = F.price[grp]
            tk = F.tech[grp]
            cheaper = (p[None, :] < 0.95 * p[:, None]) & (tk[None, :] != tk[:, None])
            F.rival[grp] = cheaper.sum(axis=1) / (len(grp) - 1)
    # demand outlook follows own sales trend
    growth = (F.sales_month - F.sales_ewma) / np.maximum(F.sales_ewma, 1.0)
    os_ = float(fc["outlook_speed"])
    F.outlook[:] = np.clip((1 - os_) * F.outlook + os_ * (0.5 + np.clip(growth, -0.5, 0.5)), 0.0, 1.0)
