# 5G C-Band Antenna Surrogate Modeling & Inverse Optimization

ML surrogate modeling and particle swarm optimization (PSO) for 5G n78 C-Band (3.3–4.2 GHz) rectangular and circular microstrip patch antennas, paired with ANSYS HFSS verification scripts and a Streamlit interface.

![3D Antenna Models](assets/hfss_3d_models.png)

## Pipeline

1. **Latin Hypercube Sampling (`engine/generate_and_train.py`)** — 4,000 samples (2,000 rectangular, 2,000 circular) across patch, feed, ground plane, and four substrates (`Teflon`, `Rogers RT5880`, `Rogers RO4003C`, `FR-4`).
2. **Analytical EM labeling (`engine/physics_antennas.py`)** — computes resonant frequency (`f0`), input resistance (`Rin`), feedline impedance (`Z0`), total quality factor (`Q`), gain, and half-power beamwidth (`HPBW`), plus derived `S11` and `-10 dB` bandwidth.
3. **Random Forest surrogates** — 12 `scikit-learn` regressors (6 per antenna family, 150 trees, `max_depth=20`, 66/34 train/test split).
4. **Multi-swarm PSO (`engine/pso_optimizer.py`)** — searches patch and ground plane dimensions (`Lg`, `Wg`) against target `f0`, `S11`, gain, and bandwidth to return 10 distinct candidates.
5. **HFSS verification (`engine/hfss_scripts.py`, `hfss_real/`)** — exports IronPython scripts for ANSYS Electronics Desktop and compares predictions against locally solved FEM outputs.

## Surrogate accuracy (Rectangular Patch)

| Target | R² | Accuracy (100 - MAPE) | MAE |
|---|---:|---:|---:|
| Resonant Frequency (`f0`, GHz) | 0.9975 | 99.23% | 0.0292 |
| Feedline Impedance (`Z0`, Ω) | 0.9992 | 99.52% | 0.2742 |
| Beamwidth (`HPBW`, deg) | 0.9985 | 99.62% | 0.3895 |
| Antenna Gain (`dBi`) | 0.9887 | 97.79% | 0.1136 |
| Total Quality Factor (`Q`) | 0.9881 | 97.69% | 0.4871 |
| Input Resistance (`Rin`, Ω) | 0.9820 | 93.72% | 6.3511 |

Metrics for both antenna families and feature importances are in `models/all_rf_metrics.json`.

![Results & Convergence](assets/results_panel.png)

## Structure

```text
suite_app.py                     Streamlit app (synthesis, forward analysis, pipeline, benchmarks, HFSS comparison)
engine/
  generate_and_train.py          LHS dataset generation and Random Forest training
  pso_optimizer.py               Multi-swarm PSO inverse synthesizer
  physics_antennas.py            Analytical patch cavity, S11, and pattern models
  cad_3d_viewer.py               Plotly 3D geometry mesh builder
  hfss_scripts.py                ANSYS HFSS IronPython script generator
  run_real_hfss_benchmarks.py    Batch runner for reference HFSS designs
  waveguide_engine.py            Auxiliary rectangular waveguide calculations
data/                            LHS sample CSVs (rectangular and circular)
models/all_rf_metrics.json       Saved evaluation metrics (trained .pkl files are gitignored)
hfss_real/                       Solved HFSS benchmark files (.aedt, CSVs, renders, scripts)
assets/                          README figures
```

## Setup and run

```bash
pip install -r requirements.txt

# Train the 12 Random Forest models into models/ (also triggered automatically by suite_app.py)
python engine/generate_and_train.py

# Launch the Streamlit app
streamlit run suite_app.py
```

To enable one-click local HFSS runs from the app instead of script-export mode, point `AEDT_EXE` to your `ansysedtsv.exe` executable before starting Streamlit:

```bash
set AEDT_EXE=C:\path\to\ansysedtsv.exe
streamlit run suite_app.py
```
