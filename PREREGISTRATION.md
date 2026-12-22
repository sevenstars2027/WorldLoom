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

### 4.1 Record of `v0.2-m3-freeze` Blind Tests A & B (2026-12-22, commit `bf99053`)
- **Blind Test A (US Electrification 1880–1940)**: **FAILED** (`0/5` seeds passed all criteria; median `t50 = 1932.5` vs `1917.9`, error `14.6y > 10y`; `MAE = 0.175` vs S-curve `0.138`; exact conservation `0/0`).
- **Blind Test B (US IT 1970–2010)**: **FAILED** (`0/5` seeds passed all criteria on `emp_share_A_k1`; `4/5` plateaued at `36%–45%`; `seed=42 t50 = 2009.0` vs `1997.1`; exact conservation `0/0`).
- **Root causes diagnosed** (user selected Option 1):
  1. `core/finance.py`: Firms in multi-year organizational ramp-up (`ramp_left > 0`, e.g., 18–24 months) were prematurely liquidated by `bankrupt_months = 9` before completing installation; and `core/firms.py` wrote off 100% of existing plant capital (`capital_retain = 0`) even when retrofitting already-capitalized factories/offices.
  2. `core/firms.py` & `core/markets.py`: Technologies with `entry_skill < h_min` fired 100% of incumbents on adoption and blocked on-the-job training during skill shortages, locking IT into a permanent two-tier wage equilibrium (`w0/w1 = 0.27`).
  3. `configs/it_1970_2010.yaml`: Ex-ante `g_cost = 0.0140` applied hardware-only Moore's Law deflation to total IT + intangible organizational capital.

### 4.2 Post-Blind Modifications & Reclassification (`v0.3-m3-posthoc-freeze`, 2026-12-22)
- **Changes made to `core/`** (all era-agnostic, zero special cases):
  1. `core/finance.py`: Pause `distress` and `loss_streak` increments while a firm is actively in planned installation ramp-up (`ramp_left > 0`).
  2. `core/firms.py`: Retain `capital_retain = 0.50` of reusable existing plant capital on same-sector technology upgrade (with exact integer write-off conservation).
  3. `core/firms.py` & `core/markets.py`: Allow high-attention workers (`attention >= 0.78`) to receive on-the-job upskilling during `org_months > 0` rollouts or persistent hiring shortages (`unfilled > 0`).
- **Reclassification**: Per hard constraints, **US Electrification (A)** and **US IT (B)** are permanently reclassified as **POST-HOC / NON-BLIND validation** after `v0.2-m3-freeze`. All universal parameters remain strictly identical across scenarios.

### 4.3 New True Blind Test C Pre-Registered Under `v0.3-m3-posthoc-freeze`
- **Scenario**: **US Agricultural Mechanization — Tractors (1910–1960)** (`configs/tractors_1910_1960.yaml`, data `data/us_tractors_1910_1960/adoption.csv`, USDA Census of Agriculture / Olmstead & Rhode 2001 / Manuelli & Seshadri 2014).
- **Status at tag `v0.3-m3-posthoc-freeze`**: **NEVER RUN BEFORE FREEZE**. Evaluated strictly once against the unchanged `eval/criteria.yaml` (`v0.2-frozen`) on seeds `[42, 43, 44, 45, 46]`, using `firm_share_A_k1` vs `farms_with_tractors_share` (`t50_obs ≈ 1950.9`).
- **Next True Out-of-Sample Check**: M4 Recent AI Verification (2022–2026).
