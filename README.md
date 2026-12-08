# Physics-Gated Hybrid Learning for Uncertainty-Aware Horizontal Wellbore Geosteering under Sensor Dropouts

![Python](https://img.shields.io/badge/Python-3.13%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)
![XGBoost](https://img.shields.io/badge/XGBoost-Hist-189ab4)
![Validation](https://img.shields.io/badge/CV-5--Fold%20GroupKFold%20(773%20Wells)-2e7d32)

An end-to-end, physics-informed machine learning pipeline for **automated horizontal wellbore geosteering**—predicting continuous **True Vertical Thickness (TVT)** and discrete **stratigraphic rock formations (`Geology`)** along unlabeled blind laterals using 3D wellbore trajectory, live Gamma Ray (`GR`) logs, and offset vertical typewells.

Evaluated across **773 unseen wells (3,783,989 blind rows)** via strict well-grouped 5-fold cross-validation, the **Nested Hybrid Ensemble** cuts TVT RMSE by **17.6%** over the constant-hold baseline (**13.11 ft** vs. **15.91 ft**), maintains **12.97 ft RMSE** during `GR` sensor dropouts, achieves **89.98%** empirical coverage on 90% stratified conformal intervals, and lifts formation-zone accuracy to **97.22%** (**0.3757 Macro F1**).

---

## System Architecture

<img width="4800" height="2280" alt="Code_Generated_Image (1)" src="https://github.com/user-attachments/assets/5163c9d5-9deb-408d-a09d-54b672f9d536" />


### Core Methodology
1. **Prefix Affine GR Calibration & Bayesian Physics Bank (`build_features_v6.py`)**
   - Fits a per-well linear calibration $(a_{\text{cal}}, b_{\text{cal}}, \sigma_{\text{GR}})$ on the labeled prefix to align live horizontal `GR` logs to the reference typewell.
   - Evaluates a **533-hypothesis grid** (41 dip rates $\times$ 13 curvatures) using a robust negative log-likelihood, Pearson shape correlation, smoothness priors, and out-of-bounds penalties to derive a posterior mean path (`TVT_phys_post`) and structural uncertainty (`phys_std`).
   - Extracts drill inclination, azimuth ($\sin/\cos$), multi-scale steering slopes (30/100/300-row windows), `GR` dropout masks, rolling `GR` coverage, and local typewell `GR` gradients.
2. **Constant-Anchored Physics-Gated FT-Transformer (`run_final_cv_suite.py`)**
   - Standalone physics matching exhibits high variance under sensor ambiguity (**19.00 ft RMSE**). Rather than hard-anchoring to raw physics, the network anchors at the cutoff depth (`TVT_const`) and learns a soft sigmoid trust gate $g(h) \in (0, 1)$ plus a nonlinear residual $r(h)$:
     $$\hat{y}_{\text{res}} = g(h)\cdot\Delta_{\text{phys}} + r(h)$$
   - Regularized with per-fold `RobustScaler` + `arcsinh`, Gaussian input noise (`0.08`), and feature token dropout (`0.15`) to preserve stability during prolonged `GR` dropouts.
3. **Nested Hybrid Fusion & Physical Post-Processing**
   - Combines the **Physics-Gated FT-Transformer** with a constant-anchored **XGBoost v6** regressor via nested out-of-fold weight optimization (fold FT weights: `[0.60, 0.55, 0.45, 0.50, 0.45]`).
   - Applies a 75-row rolling mean per well and a 150 ft linear ramp past the cutoff to ensure physically smooth depth transitions.
4. **Uncertainty Quantification & Formation Classification**
   - Computes distribution-free **90% stratified conformal prediction intervals** separately for `GR_Present` and `GR_Dropout` regimes.
   - Maps continuous predicted TVT to the nearest stratigraphic zone in each well's offset typewell.


<img width="7920" height="3480" alt="fig3_ieee_gated_ft_architecture" src="https://github.com/user-attachments/assets/92861222-4463-4202-8e6b-ff94fb08acd2" />

---

## 5-Fold GroupKFold Cross-Validation Results (All 773 Wells)

### TVT Regression Benchmark (3,783,989 Blind Rows)

| Model | Pooled MAE (ft) | Pooled RMSE (ft) | Fold RMSE (Mean ± Std) | GR Present RMSE (ft) | GR Dropout RMSE (ft) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Constant Hold Baseline | 11.1965 | 15.9099 | 15.8862 ± 0.8714 | 15.8467 | 16.0450 |
| Physics Bank (Posterior Mean) | 11.7235 | 19.0043 | 18.9578 ± 1.3306 | 18.9173 | 19.1900 |
| Physics-Gated FT-Transformer | 9.1532 | 13.3795 | 13.3652 ± 0.6193 | 13.4423 | 13.2433 |
| XGBoost v6 (Const-Anchored) | 9.3817 | 13.3972 | 13.3750 ± 0.7768 | 13.4624 | 13.2558 |
| **Nested Hybrid Ensemble** | **9.0527** | **13.1146** | **13.0988 ± 0.6479** | **13.1799** | **12.9731** |

- **Learned Physics Gate Stats (OOF):** Mean = `0.591` | P10 = `0.234` | P90 = `0.833`

### Stratified Conformal Prediction (Target Coverage = 90%)

| Stratum | Target Coverage | Empirical Coverage (Mean ± Std) | Mean Interval Width (ft) |
| :--- | :---: | :---: | :---: |
| GR_Present | 0.90 | 0.8998 ± 0.0085 | 41.86 ± 0.28 |
| GR_Dropout | 0.90 | 0.9006 ± 0.0339 | 40.49 ± 1.23 |
| **Overall** | **0.90** | **0.8998 ± 0.0142** | **41.44 ± 0.52** |

### Stratigraphic Formation-Zone Classification

| Model | Zone Accuracy | Zone Weighted F1 | Zone Macro F1 |
| :--- | :---: | :---: | :---: |
| Constant Hold Baseline | 0.9574 | 0.9563 | 0.3375 |
| Physics Bank (Posterior Mean) | 0.9577 | 0.9593 | 0.3357 |
| Physics-Gated FT-Transformer | 0.9709 | 0.9685 | 0.3602 |
| XGBoost v6 (Const-Anchored) | 0.9718 | **0.9699** | 0.3579 |
| **Nested Hybrid Ensemble** | **0.9722** | 0.9696 | **0.3757** |


<img width="8160" height="2580" alt="fig4_ieee_results_benchmark" src="https://github.com/user-attachments/assets/12223cdb-8168-41c2-ab5c-81dd9dbabd69" />

---

## Repository Structure

```text
physics-gated-geosteering/
├── build_features_v6.py          # Affine GR calibration, Bayesian physics solver & trajectory features
├── run_final_cv_suite.py         # 5-fold GroupKFold CV, model checkpointing, conformal UQ & zone F1
├── plot_final_results.py         # Generates OOF well profiles, gate diagnostics & error-vs-distance plots
├── predict_test.py               # 5-fold unseen-well inference & submission.csv generator
├── generate_ieee_diagrams.py     # Generates 300-DPI PNG & vector PDF workflow/architecture diagrams
├── results/                      # Saved 5-fold benchmark CSV tables and metadata
│   ├── cv5_summary_v6.csv
│   ├── cv5_conformal_v6.csv
│   ├── cv5_formation_f1_v6.csv
│   └── cv5_meta.json
├── figures/                      # IEEE architecture diagrams and 5-fold diagnostic plots
├── legacy/                       # Archived EDA notebook and v4/v5 FastDTW ablation scripts
├── requirements.txt              # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
Place the competition well CSVs (`*__horizontal_well.csv` and `*__typewell.csv`) inside `train/` (and `test/` for inference), then run:

```bash
# Step 1: Build v6 physics and trajectory features
python build_features_v6.py

# Step 2: Run 5-fold GroupKFold CV, save fold checkpoints & OOF predictions
python run_final_cv_suite.py --data-dir ./train

# Step 3: Generate diagnostic plots and IEEE architecture figures
python plot_final_results.py --artifact-dir ./train/artifacts
python generate_ieee_diagrams.py

# Step 4: Score unseen test wells and generate submission.csv
python predict_test.py --test-dir ./test --model-dir ./train/artifacts/cv5_models --out-dir ./submission_out
```

---

## Key Highlights
- **Leakage-Free Well Validation:** Every scaler, neural checkpoint, ensemble weight, and conformal quantile is fit strictly out-of-fold grouped by `WELL_ID`.
- **Sensor-Dropout Resilience:** Achieves lower RMSE during `GR` dropouts (`12.97 ft`) than Constant Hold (`16.05 ft`) or standalone physics (`19.19 ft`).
- **Calibrated Risk Bounds:** Delivers exact 90% empirical coverage (`89.98%` overall, `90.06%` under `GR` dropout) for operational geosteering decisions.
