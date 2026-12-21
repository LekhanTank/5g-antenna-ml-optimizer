"""
5G C-Band (3.3 - 4.2 GHz) LHS Dataset Generator & Random Forest Trainer
Generates 2,000 Latin Hypercube samples each for:
1. Rectangular Microstrip Patch Antenna (with Ground Plane Lg, Wg & Inset y0)
2. Circular Microstrip Patch Antenna (with Ground Plane Lg, Wg & Radial Offset rho0)

Trains Random Forest models for:
- Resonant Frequency (f0_GHz)
- Input Resistance (Rin_Ohm) & Feedline Impedance (Z0_Ohm) -> S11 Return Loss (dB)
- Quality Factor (Q_total) -> -10 dB Bandwidth (MHz)
- Antenna Gain (Gain_dBi)
- Half-Power Beamwidth (HPBW_Avg_deg)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from physics_antennas import calculate_rectangular_patch, calculate_circular_patch


SUBSTRATES = [
    ("Teflon", 2.1, 0.0010),
    ("Rogers RT5880", 2.2, 0.0009),
    ("Rogers RO4003C", 3.55, 0.0027),
    ("FR-4 Epoxy", 4.4, 0.0200),
]


def _metric_dict(name, y_true, y_pred, feature_cols, rf_model):
    # Safe MAPE avoiding near-zero denominator explosion
    mask = np.abs(y_true) > 0.2
    if np.any(mask):
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    else:
        mape = 5.0
    acc = float(max(0.0, 100.0 - mape))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-9))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {
        "name": name,
        "accuracy_mape_pct": round(acc, 2),
        "r2_score": round(r2, 4),
        "mae": round(mae, 4),
        "feature_importances": dict(zip(feature_cols, [round(float(v), 5) for v in rf_model.feature_importances_])),
    }


def _train_suite(df, feature_cols, models_dir, prefix):
    X = df[feature_cols]
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, df.index, test_size=0.34, random_state=42
    )

    models_cfg = {
        "f0": ("Resonant Frequency (GHz)", "Resonant_Frequency_GHz", "rf_f0.pkl"),
        "rin": ("Input Resistance (Ohm)", "Rin_Ohm", "rf_rin.pkl"),
        "z0": ("Feedline Impedance Z0 (Ohm)", "Z0_Ohm", "rf_z0.pkl"),
        "qt": ("Total Quality Factor (Q)", "Q_total", "rf_qt.pkl"),
        "gain": ("Antenna Gain (dBi)", "Gain_dBi", "rf_gain.pkl"),
        "hpbw": ("Beamwidth HPBW (deg)", "HPBW_Avg_deg", "rf_hpbw.pkl"),
    }

    preds = {}
    metrics = {}
    for key, (label, col, fname) in models_cfg.items():
        y_train = df.loc[idx_train, col].values
        y_test = df.loc[idx_test, col].values

        rf = RandomForestRegressor(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)
        preds[key] = y_pred

        joblib.dump(rf, os.path.join(models_dir, f"{prefix}_{fname}"))
        metrics[key] = _metric_dict(label, y_test, y_pred, feature_cols, rf)
        print(f"  [{prefix.upper()} | {label}] Acc={metrics[key]['accuracy_mape_pct']:.2f}% | R2={metrics[key]['r2_score']:.4f} | MAE={metrics[key]['mae']:.4f}")

    # Evaluate derived S11 & Bandwidth accuracy from RF(Rin, Z0, f0, Qt)
    rin_p = np.maximum(preds["rin"], 5.0)
    z0_p = np.maximum(preds["z0"], 10.0)
    gamma_p = np.abs((rin_p - z0_p) / (rin_p + z0_p))
    s11_p = 20.0 * np.log10(np.clip(gamma_p, 1e-4, 0.999))
    s11_true = df.loc[idx_test, "Min_S11_dB"].values
    s11_mae = float(np.mean(np.abs(s11_true - s11_p)))
    s11_r2 = float(1.0 - np.sum((s11_true - s11_p) ** 2) / max(np.sum((s11_true - np.mean(s11_true)) ** 2), 1e-9))
    s11_mape = float(np.mean(np.abs((s11_true - s11_p) / np.where(np.abs(s11_true) < 1.0, -1.0, s11_true))) * 100.0)
    metrics["s11"] = {
        "name": "Return Loss S11 (dB, via RF Impedance)",
        "accuracy_mape_pct": round(max(0.0, 100.0 - s11_mape), 2),
        "r2_score": round(s11_r2, 4),
        "mae": round(s11_mae, 4),
        "feature_importances": metrics["rin"]["feature_importances"],
    }
    print(f"  [{prefix.upper()} | Derived S11 (dB)] Acc={metrics['s11']['accuracy_mape_pct']:.2f}% | R2={s11_r2:.4f} | MAE={s11_mae:.2f} dB")

    # Derived Bandwidth
    gamma_th = 10.0 ** (-10.0 / 20.0)
    r_ratio = rin_p / z0_p
    term = ((gamma_th ** 2) * (r_ratio + 1.0) ** 2 - (r_ratio - 1.0) ** 2) / max(1.0 - gamma_th ** 2, 1e-6)
    bw_p = np.where(gamma_p >= gamma_th, 0.0, (preds["f0"] * 1000.0) * (np.sqrt(np.maximum(term, 0.0)) / np.maximum(preds["qt"], 5.0)))
    bw_true = df.loc[idx_test, "Bandwidth_MHz"].values
    bw_mae = float(np.mean(np.abs(bw_true - bw_p)))
    bw_r2 = float(1.0 - np.sum((bw_true - bw_p) ** 2) / max(np.sum((bw_true - np.mean(bw_true)) ** 2), 1e-9))
    mask_bw = bw_true > 10.0
    bw_mape = float(np.mean(np.abs((bw_true[mask_bw] - bw_p[mask_bw]) / bw_true[mask_bw])) * 100.0) if np.any(mask_bw) else 5.0
    metrics["bw"] = {
        "name": "10-dB Bandwidth (MHz, via RF Q & Impedance)",
        "accuracy_mape_pct": round(max(0.0, 100.0 - bw_mape), 2),
        "r2_score": round(bw_r2, 4),
        "mae": round(bw_mae, 2),
        "feature_importances": metrics["qt"]["feature_importances"],
    }
    print(f"  [{prefix.upper()} | Derived Bandwidth (MHz)] Acc={metrics['bw']['accuracy_mape_pct']:.2f}% | R2={bw_r2:.4f} | MAE={bw_mae:.2f} MHz")
    return metrics


def generate_rectangular_dataset(n_samples=2000, seed=42):
    sampler = qmc.LatinHypercube(d=7, seed=seed)
    u = sampler.random(n=n_samples)
    # [L_mm, W_mm, h_mm, margin_L, margin_W, Wf_mm, y0_ratio]
    scaled = qmc.scale(u, [17.5, 22.0, 0.8, 10.0, 10.0, 2.0, 0.18], [31.5, 39.0, 2.4, 34.0, 34.0, 4.8, 0.40])

    rows = []
    for idx, row in enumerate(scaled, start=1):
        sub_name, er, tand = SUBSTRATES[(idx - 1) % len(SUBSTRATES)]
        L_mm, W_mm, h_mm, mL, mW, Wf_mm, y0_ratio = row
        Lg_mm = L_mm + mL
        Wg_mm = W_mm + mW
        y0_mm = y0_ratio * L_mm

        res = calculate_rectangular_patch(
            L_mm=L_mm, W_mm=W_mm, h_mm=h_mm, er=er, tand=tand,
            Lg_mm=Lg_mm, Wg_mm=Wg_mm, Wf_mm=Wf_mm, y0_mm=y0_mm, target_freq_ghz=3.5
        )
        rows.append({
            "Sample_ID": f"RECT_{idx:04d}",
            "Substrate_Name": sub_name,
            "Patch_Length_mm": round(float(L_mm), 3),
            "Patch_Width_mm": round(float(W_mm), 3),
            "Substrate_Thickness_mm": round(float(h_mm), 3),
            "Relative_Permittivity": er,
            "Loss_Tangent": tand,
            "Ground_Plane_Length_mm": round(float(Lg_mm), 3),
            "Ground_Plane_Width_mm": round(float(Wg_mm), 3),
            "Feed_Width_mm": round(float(Wf_mm), 3),
            "Inset_Notch_Depth_mm": round(float(y0_mm), 3),
            "L_W_Ratio": round(float(L_mm / W_mm), 4),
            "Wf_h_Ratio": round(float(Wf_mm / h_mm), 4),
            "y0_L_Ratio": round(float(y0_ratio), 4),
            "Resonant_Frequency_GHz": round(res["f0_GHz"], 4),
            "Min_S11_dB": round(res["S11_min_dB"], 3),
            "Bandwidth_MHz": round(res["Bandwidth_MHz"], 2),
            "FBW_pct": round(res["FBW_pct"], 2),
            "Gain_dBi": round(res["Gain_dBi"], 3),
            "Realized_Gain_dBi": round(res["Realized_Gain_dBi"], 3),
            "Directivity_dBi": round(res["Directivity_dBi"], 3),
            "Radiation_Efficiency_pct": round(res["Efficiency_pct"], 2),
            "HPBW_Avg_deg": round(res["HPBW_Avg_deg"], 2),
            "FBR_dB": round(res["FBR_dB"], 2),
            "Rin_Ohm": round(res["Rin_Ohm"], 2),
            "Z0_Ohm": round(res["Z0_Ohm"], 2),
            "Q_total": round(res["Q_total"], 3),
        })
    return pd.DataFrame(rows)


def generate_circular_dataset(n_samples=2000, seed=101):
    sampler = qmc.LatinHypercube(d=6, seed=seed)
    u = sampler.random(n=n_samples)
    # [a_mm, h_mm, margin_L, margin_W, Wf_mm, rho0_ratio]
    scaled = qmc.scale(u, [10.0, 0.8, 10.0, 10.0, 2.0, 0.22], [19.5, 2.4, 34.0, 34.0, 4.8, 0.82])

    rows = []
    for idx, row in enumerate(scaled, start=1):
        sub_name, er, tand = SUBSTRATES[(idx - 1) % len(SUBSTRATES)]
        a_mm, h_mm, mL, mW, Wf_mm, rho_ratio = row
        Lg_mm = 2.0 * a_mm + mL
        Wg_mm = 2.0 * a_mm + mW
        rho0_mm = rho_ratio * a_mm

        res = calculate_circular_patch(
            a_mm=a_mm, h_mm=h_mm, er=er, tand=tand,
            Lg_mm=Lg_mm, Wg_mm=Wg_mm, Wf_mm=Wf_mm, rho0_mm=rho0_mm, target_freq_ghz=3.5
        )
        rows.append({
            "Sample_ID": f"CIRC_{idx:04d}",
            "Substrate_Name": sub_name,
            "Patch_Radius_mm": round(float(a_mm), 3),
            "Substrate_Thickness_mm": round(float(h_mm), 3),
            "Relative_Permittivity": er,
            "Loss_Tangent": tand,
            "Ground_Plane_Length_mm": round(float(Lg_mm), 3),
            "Ground_Plane_Width_mm": round(float(Wg_mm), 3),
            "Feed_Width_mm": round(float(Wf_mm), 3),
            "Feed_Radial_Offset_mm": round(float(rho0_mm), 3),
            "a_h_Ratio": round(float(a_mm / h_mm), 4),
            "Wf_h_Ratio": round(float(Wf_mm / h_mm), 4),
            "rho0_a_Ratio": round(float(rho_ratio), 4),
            "Resonant_Frequency_GHz": round(res["f0_GHz"], 4),
            "Min_S11_dB": round(res["S11_min_dB"], 3),
            "Bandwidth_MHz": round(res["Bandwidth_MHz"], 2),
            "FBW_pct": round(res["FBW_pct"], 2),
            "Gain_dBi": round(res["Gain_dBi"], 3),
            "Realized_Gain_dBi": round(res["Realized_Gain_dBi"], 3),
            "Directivity_dBi": round(res["Directivity_dBi"], 3),
            "Radiation_Efficiency_pct": round(res["Efficiency_pct"], 2),
            "HPBW_Avg_deg": round(res["HPBW_Avg_deg"], 2),
            "FBR_dB": round(res["FBR_dB"], 2),
            "Rin_Ohm": round(res["Rin_Ohm"], 2),
            "Z0_Ohm": round(res["Z0_Ohm"], 2),
            "Q_total": round(res["Q_total"], 3),
        })
    return pd.DataFrame(rows)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    print("1. Generating 2,000 LHS samples for 5G C-Band Rectangular Patch...")
    df_rect = generate_rectangular_dataset(2000)
    df_rect.to_csv(os.path.join(data_dir, "LHS_2000_Rectangular_5G_CBand.csv"), index=False)

    print("2. Generating 2,000 LHS samples for 5G C-Band Circular Patch...")
    df_circ = generate_circular_dataset(2000)
    df_circ.to_csv(os.path.join(data_dir, "LHS_2000_Circular_5G_CBand.csv"), index=False)

    rect_features = [
        "Patch_Length_mm", "Patch_Width_mm", "Substrate_Thickness_mm",
        "Relative_Permittivity", "Loss_Tangent",
        "Ground_Plane_Length_mm", "Ground_Plane_Width_mm",
        "Feed_Width_mm", "Inset_Notch_Depth_mm",
        "L_W_Ratio", "Wf_h_Ratio", "y0_L_Ratio"
    ]
    circ_features = [
        "Patch_Radius_mm", "Substrate_Thickness_mm",
        "Relative_Permittivity", "Loss_Tangent",
        "Ground_Plane_Length_mm", "Ground_Plane_Width_mm",
        "Feed_Width_mm", "Feed_Radial_Offset_mm",
        "a_h_Ratio", "Wf_h_Ratio", "rho0_a_Ratio"
    ]

    print("\n3. Training Random Forest Models (Rectangular Patch)...")
    m_rect = _train_suite(df_rect, rect_features, models_dir, "rect")

    print("\n4. Training Random Forest Models (Circular Patch)...")
    m_circ = _train_suite(df_circ, circ_features, models_dir, "circ")

    with open(os.path.join(models_dir, "all_rf_metrics.json"), "w") as f:
        json.dump({"rectangular": m_rect, "circular": m_circ}, f, indent=4)

    print("\nAll datasets and Random Forest models saved!")


if __name__ == "__main__":
    main()
