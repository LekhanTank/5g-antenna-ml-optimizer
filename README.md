# 5G C-Band Antenna Surrogate Modeling & Inverse Optimization

An end-to-end AI/ML surrogate modeling and inverse geometry optimization suite for **5G C-Band (3.3–4.2 GHz)** rectangular and circular microstrip patch antennas.

![3D Antenna Models](assets/hfss_3d_models.png)

## Overview

Conventional full-wave electromagnetic (EM) sweeps in ANSYS HFSS can take minutes per candidate geometry. This project replaces iterative manual tuning with a fast ML surrogate + swarm optimization pipeline:

1. **Latin Hypercube Sampling (LHS):** Generates **4,000** space-filling antenna samples (`2,000` rectangular + `2,000` circular patches) across `11–12` geometric and substrate features (`Teflon`, `Rogers RT5880`, `Rogers RO4003C`, `FR-4 Epoxy`).
2. **Multi-Target Random Forest Surrogates (`scikit-learn`):** Trains `12` Random Forest regressors (`150` trees, `max_depth=20`, `66/34` train-test split) to predict resonant frequency (`f0`), input resistance (`Rin`), feedline impedance (`Z0`), quality factor (`Q`), gain, and half-power beamwidth (`HPBW`), plus derived `S11` return loss and `-10 dB` bandwidth.
3. **Multi-Objective Particle Swarm Optimization (PSO):** Searches the trained surrogate space to synthesize target antenna dimensions in seconds.
4. **ANSYS HFSS Verification & Streamlit Suite:** Generates PyAEDT / HFSS scripts for full-wave validation and provides an interactive 3D CAD, radiation-pattern, and convergence dashboard (`suite_app.py`).

## Surrogate Model Accuracy (`Rectangular Patch`, `R²` & `MAPE`)

| Target Parameter | `R²` Score | Accuracy (`100 - MAPE`) | MAE |
|---|---:|---:|---:|
| Resonant Frequency (`f0`, GHz) | `0.9975` | `99.23%` | `0.0292` |
| Feedline Impedance (`Z0`, Ω) | `0.9992` | `99.52%` | `0.2742` |
| Beamwidth (`HPBW`, deg) | `0.9985` | `99.62%` | `0.3895` |
| Antenna Gain (`dBi`) | `0.9887` | `97.79%` | `0.1136` |
| Total Quality Factor (`Q`) | `0.9881` | `97.69%` | `0.4871` |
| Input Resistance (`Rin`, Ω) | `0.9820` | `93.72%` | `6.3511` |

*(Full metrics for both Rectangular and Circular patch models are stored in `models/all_rf_metrics.json`.)*

![Results & Convergence](assets/results_panel.png)

## Project Structure

```text
├── suite_app.py                 # Interactive Streamlit dashboard (3D CAD, PSO, Radiation, HFSS)
├── engine/
│   ├── generate_and_train.py    # 4,000-sample LHS generator + Random Forest training pipeline
│   ├── pso_optimizer.py         # Multi-objective PSO inverse geometry synthesizer
│   ├── physics_antennas.py      # Electromagnetic analytical & pattern models
│   ├── cad_3d_viewer.py         # 3D patch geometry mesh builder (Plotly)
│   ├── hfss_scripts.py          # Automated ANSYS HFSS PyAEDT script generator
│   └── run_real_hfss_benchmarks.py
├── data/                        # 4,000 LHS samples (Rectangular & Circular CSVs)
├── models/all_rf_metrics.json   # Trained model evaluation metrics & feature importances
├── hfss_real/                   # Reference ANSYS HFSS benchmark specs, CSVs, and 3D plots
└── assets/                      # Architecture and result figures
```

## Quick Start

```bash
pip install -r requirements.txt

# Train the 12 Random Forest surrogate models (saves .pkl files in models/)
python engine/generate_and_train.py

# Launch the interactive Streamlit suite (also auto-trains if .pkl files are absent)
streamlit run suite_app.py
```
