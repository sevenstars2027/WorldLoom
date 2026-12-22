"""Bit-exact reproducibility tests."""
from pathlib import Path

from core import config_hash, load_config, run

CFG = Path(__file__).resolve().parents[1] / "configs" / "m1_abstract.yaml"
SMALL = {
    "scale": {"workers": 1200, "owners": 100, "regions": 4},
    "initial": {"firms": {"A.k0": 50, "B.k0": 25}},
}


def test_bit_exact_determinism():
    w1 = run(CFG, seed=123, months=240, overrides=SMALL)
    w2 = run(CFG, seed=123, months=240, overrides=SMALL)
    assert w1.cfg_hash == w2.cfg_hash
    assert w1.hashes == w2.hashes
    assert len(w1.hashes) == 240
    for r1, r2 in zip(w1.metrics, w2.metrics):
        for k in r1:
            v1, v2 = r1[k], r2[k]
            if isinstance(v1, float) and v1 != v1:  # NaN
                assert v2 != v2
            else:
                assert v1 == v2, f"mismatch on {k} at month {r1['month']}"


def test_different_seed_diverges():
    w1 = run(CFG, seed=123, months=60, overrides=SMALL)
    w2 = run(CFG, seed=124, months=60, overrides=SMALL)
    assert w1.hashes != w2.hashes


def test_config_hash_sensitivity():
    c1 = load_config(CFG)
    c2 = load_config(CFG, {"firm": {"peer_weight": 0.0}})
    assert config_hash(c1) != config_hash(c2)
