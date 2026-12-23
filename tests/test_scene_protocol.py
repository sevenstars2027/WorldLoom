"""Tests for engine-agnostic scene_frame v1.0 protocol."""
from __future__ import annotations

import json
from pathlib import Path

from core import export_scene_json, load_config, record_scene, run
from core.scene_protocol import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]


def _small_cfg() -> dict:
    cfg = load_config(ROOT / "configs" / "m1_abstract.yaml")
    cfg["scale"] = {"workers": 800, "owners": 80, "regions": 4}
    cfg["initial"]["firms"] = {"A.k0": 24, "B.k0": 40}
    for t in cfg["technologies"]:
        if t["sector"] == "A" and t["key"] == "k1":
            t["learn_c0"] = float(t["learn_c0"]) * 0.1
    return cfg


def test_scene_protocol_schema_and_zero_impact_on_simulation():
    cfg = _small_cfg()
    w_ref = run(cfg, seed=77, months=48)
    bundle = record_scene(cfg, seed=77, months=48, max_agents=200, stride=4)

    assert bundle["schema_version"] == SCHEMA_VERSION
    assert bundle["meta"]["seed"] == 77
    assert bundle["meta"]["config_hash"] == w_ref.cfg_hash
    # Recording a 3D scene must never perturb the core simulation RNG or state hash
    assert bundle["meta"]["final_state_hash"] == w_ref.hashes[-1]
    assert bundle["meta"]["agents_sampled"] == 200
    assert len(bundle["layout"]["districts"]) == 4
    assert len(bundle["layout"]["firms"]) == 80
    assert len(bundle["layout"]["agents"]) == 200
    assert len(bundle["frames"]) >= 12
    assert bundle["frames"][0]["m"] == 1
    assert bundle["frames"][-1]["m"] == 48
    # Exact conservation across every recorded keyframe
    assert all(fr["kpi"]["res"] == 0 for fr in bundle["frames"])


def test_scene_protocol_bit_exact_determinism_and_export(tmp_path: Path):
    cfg = _small_cfg()
    b1 = record_scene(cfg, seed=19, months=36, max_agents=160, stride=6)
    b2 = record_scene(cfg, seed=19, months=36, max_agents=160, stride=6)

    p1 = export_scene_json(tmp_path / "run1.scene.json", b1)
    p2 = export_scene_json(tmp_path / "run2.scene.json", b2)
    s1 = p1.read_text(encoding="utf-8")
    s2 = p2.read_text(encoding="utf-8")
    assert s1 == s2
    parsed = json.loads(s1)
    assert parsed["schema_version"] == "1.0"
    assert len(parsed["frames"][-1]["agents"]) == 160
