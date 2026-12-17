import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physics import csr, crr_75, msf, factor_of_safety, rd_factor
from dataset import generate
from model import LogisticRegression, roc_auc

def test_rd_decreases_with_depth():
    assert rd_factor(2, 7.5) > rd_factor(10, 7.5) > 0

def test_crr_increases_with_n():
    assert crr_75(5) < crr_75(15) < crr_75(30)

def test_crr_known_value():
    # Idriss-Boulanger curve: (N1)60cs=15 -> CRR7.5 approx 0.16
    assert abs(crr_75(15) - 0.16) < 0.03

def test_msf_at_75_is_one():
    assert abs(msf(7.5) - 1.0) < 0.05

def test_above_water_table_safe():
    assert factor_of_safety(0.4, 1.0, 2.0, 7.5, 5) == float("inf")

def test_loose_shallow_strong_shaking_liquefies():
    assert factor_of_safety(0.35, 4, 1.0, 7.5, 6) < 1.0

def test_dense_resists():
    assert factor_of_safety(0.15, 6, 1.5, 6.5, 30) > 1.0

def test_dataset_balanced_and_shaped():
    X, y, fs = generate(1000, seed=1)
    assert X.shape == (1000, 6) and 0.1 < y.mean() < 0.9

def test_model_learns():
    X, y, _ = generate(3000, seed=3)
    m = LogisticRegression(epochs=800).fit(X[:2400], y[:2400])
    p = m.predict_proba(X[2400:])
    assert roc_auc(y[2400:], p) > 0.90
    assert ((p > 0.5).astype(int) == y[2400:]).mean() > 0.85

def test_weight_signs_make_physical_sense():
    X, y, _ = generate(3000, seed=3)
    m = LogisticRegression(epochs=800).fit(X, y)
    w = dict(zip(["amax_g","mw","depth_m","gw_depth_m","n160cs","fines_pct"], m.w))
    assert w["amax_g"] > 0      # stronger shaking -> more risk
    assert w["n160cs"] < 0      # denser soil -> less risk

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print("PASS", fn.__name__)
    print(f"{len(fns)}/{len(fns)} tests passed")
