# WorldLoom `scene_frame` v1.0 Protocol

Engine-agnostic 3D scene stream decoupling `core/` (deterministic rule-based economics & agency engine) from any 3D renderer:
- **Browser WebGL** (`ui/sandbox3d.py` via Three.js, zero installation)
- **Unreal Engine 5 / Unity** (import exported `*.scene.json` or stream identical JSON frames over WebSocket without modifying `core/`)

## Guarantee
Recording a scene via `core.record_scene(cfg, seed, months)` **never touches `World.rng`**. Its `meta.final_state_hash` is guaranteed bit-exact identical to `core.run(cfg, seed, months)` and every frame asserts `kpi.res == 0` (exact integer conservation).

## Top-Level Structure
```json
{
  "schema_version": "1.0",
  "meta": {
    "name": "uk_textile_1780_1860",
    "start_year": 1780.0,
    "end_year": 1860.0,
    "months": 960,
    "stride": 6,
    "config_hash": "a1b2c3d4...",
    "seed": 42,
    "final_state_hash": "9f8e7d6c...",
    "workers_total": 8000,
    "agents_sampled": 640,
    "firms_total": 600
  },
  "layout": {
    "districts": [{"id": 0, "cx": -54.0, "cz": -48.0, "plaza": [-54.0, -48.0], "academy": [-42.5, -36.5]}],
    "bank": {"x": 0.0, "z": 0.0},
    "tech_keys": ["A.k0", "A.k1", "B.k0"],
    "tech_sectors": [0, 0, 1],
    "sector_names": ["A", "B"],
    "firms": [{"id": 0, "r": 0, "x": -34.2, "z": -31.8, "rot": 0.0}],
    "agents": [{"slot": 0, "id": 0, "r": 0, "hx": -88.4, "hz": -62.1, "opt": 0.54, "att": 0.62}]
  },
  "frames": [
    {
      "m": 1,
      "firms": [[0, 0, 100, 0, 0, 18, 20.1, 14.2]],
      "agents": [[1, 0, 0, 12, 5, 0, 82.4, 20.1, 20.0, 0]],
      "regions": [{"r": 0, "k1_share": 0.0, "unemp": 0.041, "anx": 0.14, "resist": 0.0, "aware": 0.0}],
      "kpi": {
        "pen_cap": 0.0, "pen_out": 0.0, "emp_k0": 1750, "emp_k1": 0, "emp_b": 5850,
        "unemp": 400, "train": 0, "unemp_rate": 0.05, "mean_anx": 0.15, "mean_thr": 0.01,
        "gini": 0.19, "prod_a": 1.0, "price_a": 14.2, "online": 0.0, "loans": 0, "res": 0
      }
    }
  ]
}
```

## Compact Tuple Encodings
- `frames[i].firms[j]`: `[firm_id, tech_idx, cap_level_pct, ramp_flag(0/1), distress_flag(0/1), headcount, wage_offer_cur, price_cur]`
- `frames[i].agents[k]`: `[status(0=unemp,1=emp,2=retrain), occ_idx, employer_id(-1 if none), anxiety_pct(0..100), threat_pct(0..100), aware_k1(0/1), cash_cur, wage_cur, w_ref_cur, switches, age_yr, dependents, tenure_yr, rel_dep_pct(0..100), hired_via_ref(0/1)]`

## Coordinate System (Right-Handed Y-Up)
- Units are meters in a `[-105, +105]` valley centered on the Grand Bank island `(0, 0)`.
- A north-south river channel occupies `|x| <= 12` (curving gently around the central island), cleanly separating West districts (`0, 2`) from East districts (`1, 3`).
- Unity (left-handed Y-up) simply mirrors `z -> -z`; Unreal Engine 5 (left-handed Z-up, cm) maps `(x, y, z) -> (x * 100, z * 100, y * 100)`.
