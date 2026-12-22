# WorldLoom Pre-Registration & M3 Blind-Test Freeze

- **Date**: 2026-12-22
- **Freeze Tag**: `v0.2-m3-freeze`
- **Calibration Scenario Completed (M2)**: First Industrial Revolution — British Cotton Weaving (1780–1860), `configs/uk_textile_1780_1860.yaml` (`config_hash = 1322197cd47f5164`, 5/5 full-scale seeds passed all 14 checks, conservation residual = 0).
- **Criteria File Locked**: `eval/criteria.yaml` (`version: "0.2-frozen"`, `status: "LOCKED_FOR_M3_BLIND_TESTS"`).

---

## 1. Frozen Core & Universal Mechanism Parameters

The entire `core/` simulation engine (including the general pluggable `channels.internet` opinion channel, disabled in M2 and Blind A) and all universal behavioral, firm-decision, banking-structure, and labor-market parameters calibrated in M2 are **strictly frozen** at tag `v0.2-m3-freeze` and **must not be modified** for Blind Test A or Blind Test B:

- **Firm decision rules (`firm.*`)**: `inv_target=0.20`, `ewma=0.25`, `markup_step=0.01`, `markup_min=0.0`, `markup_max=0.45`, `wage_step=0.01`, `fire_cap=0.08`, `ramp_eff=0.55`, `p_review=0.010`, `payback_median=36.0`, `payback_sigma=1.15`, `peer_weight=0.45`, `n_peer=8`, `cash_buffer_months=1.0`, `dividend_rate=0.50`, `bankrupt_months=9`, `loss_exit_months=24`, `invest_gap=0.10`, `max_expand_rate=0.010`, `outlook_speed=0.10`, `rival_weight=0.50`, `depreciation=0.005`, `entry_prob=0.015`, `entry_profit_ref=0.01`, `entry_min_months=6.0`.
- **Bank rules (`bank.*`, except era interest rate `r_loan`)**: `ltv=0.50`, `ltv_unconstrained=false`, `car_min=0.08`, `car_target=0.12`, `amortization=0.01`, `dividend_rate=0.50`, `tighten=20.0`.
- **Labor & household rules (`labor.*`, `households.*`)**: `n_cand=6`, `n_rounds=3`, `mobility=0.12`, `ojs_premium=0.05`, `h_min=0.20`, `n_shop=5`, `shop_rounds=3`, `local_bonus=0.8`, `price_sens_median=1.5`, `price_sens_sigma=0.35`, `c_inc=0.90`, `c_wealth=0.05`, `res_ratio=0.90`, `res_decay=0.04`, `p_ojs=0.02`, `eta_learn=0.05`, `eta_decay=0.005`, `h0_after_training=0.50`, `retrain.*`.
- **Individual perception & emotion (`behavior.*`)**: all parameters frozen (`loss_aversion=2.25`, `chi_consume=0.30`, `chi_reswage=0.20`, `chi_search=2.0`, `chi_train=0.50`, etc.).

---

## 2. Allowed Scenario-Specific Ex-Ante Inputs (Blind Tests A & B)

Only empirically grounded, era-specific configuration inputs drawn from published economic/technical literature may differ across blind-test YAML files (never tuned after viewing simulation output):

1. **Time horizon**: `start_year`, `end_year`, `run.months`.
2. **Sector scale & consumption basket**: `sectors`, `initial.occupation_shares`, `initial.firms`, `consumption_basket` (matching the target industry's empirical employment/expenditure share in that era).
3. **Technology attributes (`technologies`)**: `available_from`, `theta`, `q`, `kappa`, `m`, `g_perf`, `g_cost`, `b_learn`, `train_months`, `org_months`, `entry_skill` (`self_iter: 0.0` for all pre-AI revolutions).
4. **Era financing cost**: `bank.r_loan` from historical interest-rate series.
5. **Information channels**: `channels.mass_media.reach` and (for Blind B / IT 1970–2010 only) `channels.internet` reach ramp grounded in published internet adoption data.

---

## 3. Blind Tests & Locked Pass/Fail Criteria

| Test | Scenario | Evaluation Window | Seeds |
|---|---|---|---|
| **Blind Test A** | Second Industrial Revolution — US Industrial Electrification | 1880–1940 (720 months) | `[42, 43, 44, 45, 46]` |
| **Blind Test B** | Third Industrial Revolution — US Information Technology / Computers | 1970–2010 (480 months) | `[42, 43, 44, 45, 46]` |

**Pass/fail criteria (`eval/criteria.yaml` v0.2-frozen, evaluated on 5-seed median and per-seed pass rate):**
1. **Exact conservation**: all 5 ledger residuals `== 0` on every simulated month.
2. **Inflection timing**: `|t50_sim - t50_obs| <= 10.0` years on primary technology penetration curve.
3. **Beat both baselines**: penetration `MAE_sim < MAE_no_change` AND `MAE_sim < MAE_simple_s_curve` (fitted strictly on pre-takeoff observations `0 < p <= 0.15`).
4. **Direction checks**: old-technology occupation declines, relative wage diverges (or skill/wage dispersion shifts in historical direction), sector labor productivity rises, and transition inequality shifts.
5. **Micro-behavior check**: high-anxiety employed workers exhibit higher precautionary saving than low-anxiety employed workers; occupational reallocation occurs endogenously.

**Ablation suite** (reported alongside blind tests): separately disable (i) credit constraint (`ltv_unconstrained: true`), (ii) peer imitation (`peer_weight: 0.0`), (iii) retraining friction (`retrain.frictionless: true`), (iv) individual emotion/agency (`behavior.enabled: false`), and (on Blind B) (v) internet opinion channel (`channels.internet.enabled: false`).

---

## 4. Integrity & Post-Result Modification Log

- Every blind test is run **once** against the frozen `v0.2-m3-freeze` engine and ex-ante config.
- If a blind test fails any criterion, failure reasons and candidate structural/config remedies are reported to the user **without modifying frozen code or re-scoring the blind test**.
- Any subsequent change after inspecting blind-test outputs must be appended below, and that scenario is permanently reclassified as **non-blind (post-hoc calibrated)**.

*(No post-freeze modifications as of `v0.2-m3-freeze`.)*
