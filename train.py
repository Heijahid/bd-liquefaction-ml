"""Train the liquefaction screening model and report metrics.

Usage: python3 train.py
Writes data/synthetic_cases.csv and models/model.json
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from dataset import generate, FEATURES
from model import LogisticRegression, roc_auc

X, y, fs = generate(4000, seed=42)
rng = np.random.default_rng(7)
idx = rng.permutation(len(y))
tr, te = idx[:3200], idx[3200:]

model = LogisticRegression().fit(X[tr], y[tr])
p = model.predict_proba(X[te])
acc = ((p > 0.5).astype(int) == y[te]).mean()
# deterministic physics baseline on same test set
fs_acc = ((fs[te] < 1).astype(int) == y[te]).mean()

print(f"cases={len(y)}  liquefied={y.mean():.1%}")
print(f"ML model      accuracy={acc:.3f}  ROC-AUC={roc_auc(y[te], p):.3f}")
print(f"Physics FS<1  accuracy={fs_acc:.3f}  (deterministic baseline)")
print("feature weights (standardised):")
for name, w in sorted(zip(FEATURES, model.w), key=lambda t: -abs(t[1])):
    print(f"  {name:10s} {w:+.3f}")

os.makedirs("data", exist_ok=True); os.makedirs("models", exist_ok=True)
with open("data/synthetic_cases.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(FEATURES + ["fs_physics", "liquefied"])
    for row, fsv, yv in zip(X, fs, y):
        wr.writerow([f"{v:.4f}" for v in row] + [f"{fsv:.4f}", int(yv)])
model.export_json("models/model.json", FEATURES)
print("wrote data/synthetic_cases.csv, models/model.json")
