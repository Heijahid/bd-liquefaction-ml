# bd-liquefaction-ml

**Machine-learning screening of earthquake-induced soil liquefaction risk for
Bangladesh's alluvial plains** — a logistic-regression model implemented from
scratch (numpy only, no scikit-learn), trained on 4,000 synthetic case
histories generated from the Seed–Idriss simplified procedure, with a live
browser demo.

▶️ **Live demo:** https://heijahid.github.io/bd-liquefaction-ml/

## Why this exists

Much of Bangladesh sits on young, loose, saturated alluvial sand with a
shallow water table — exactly the soil that can liquefy in an earthquake,
as the region's seismic zones (including the Dauki and Madhupur faults)
remind us. Liquefaction assessment is normally a deterministic
factor-of-safety calculation. This project asks: *can an ML model learn the
triggering boundary, express risk as a probability, and tell us which
inputs matter most?*

## How it works

1. **Physics** (`src/physics.py`) — Seed & Idriss (1971) simplified
   procedure: CSR from PGA, stresses and the Idriss (1999) `rd` factor;
   CRR from the Idriss & Boulanger (2008) (N1)60cs curve; magnitude scaling
   factor MSF.
2. **Synthetic dataset** (`src/dataset.py`) — 4,000 cases sampled from
   Bangladesh-like ranges (PGA 0.05–0.45 g, Mw 5.5–8.0, groundwater
   0.5–4 m, (N1)60cs 3–35), labelled liquefied / not by FS < 1 with
   lognormal scatter (σ = 0.25 in ln FS) mimicking real case-history spread.
3. **Model** (`src/model.py`) — logistic regression from scratch:
   standardisation, gradient descent, L2 regularisation, ROC-AUC.
4. **Demo** (`index.html`) — trained coefficients exported to JSON and
   embedded in a slider UI showing P(liquefaction), the physics FS, and a
   probability-vs-SPT curve.

## Results (held-out 800 cases)

| Method | Accuracy | ROC-AUC |
|---|---|---|
| ML logistic regression | 0.899 | **0.963** |
| Deterministic physics FS < 1 | 0.911 | — |

Honest reading: the physics rule is slightly more accurate on its own
synthetic labels (unsurprising — it generated them, minus scatter). The
model's value is the **calibrated probability** and **feature ranking**:
SPT blow count (−3.12) and PGA (+2.70) dominate, then magnitude (+1.09);
fines content barely matters once (N1)60cs already includes the fines
correction — exactly as geotechnical theory predicts. That the learned
weights match physics is the sanity check.

## Run it

```bash
python3 train.py            # regenerates data + model, prints metrics
python3 tests/test_all.py   # 10 tests: physics values, learning, weight signs
```

Only dependency: numpy.

## ⚠️ Data honesty & limitations

- **The dataset is synthetic.** No field case histories were collected.
  The model reproduces the Seed–Idriss boundary smoothly; it has not seen
  a real earthquake. Real liquefaction models (e.g. Boulanger & Idriss)
  are calibrated on hundreds of documented case histories.
- Screening/teaching tool only — **never for design**. A real assessment
  needs boreholes, SPT/CPT with proper corrections, groundwater monitoring
  and a qualified geotechnical engineer.
- SPT-based triggering only; no CPT, Vs, aging, or lateral-spreading model.

## Roadmap

- [ ] Train on published case-history data structure (user-supplied CSV)
- [ ] CPT-based features, gradient boosting comparison
- [ ] Dhaka ward-level susceptibility map from borehole archives

## Author

Heijahid — civil engineering student, BUET. Part of a daily
civil-engineering + AI open-source series.
