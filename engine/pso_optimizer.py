"""
5G C-Band Multi-Objective Particle Swarm Optimization (PSO) Inverse Design Engine
Supports BOTH:
1. Rectangular Microstrip Patch Antenna (L, W, h, Lg, Wg, Wf, y0)
2. Circular Microstrip Patch Antenna (a, h, Lg, Wg, Wf, rho0)

Optimizes simultaneously for:
- Target Resonant Frequency f0 (3.3 - 4.2 GHz 5G C-Band)
- Target Return Loss S11 (dB)
- Minimum Realized Gain (dBi)
- Minimum -10 dB Impedance Bandwidth (MHz)
- Ground Plane Dimensions (Lg, Wg) & Compactness
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)


class MultiAntennaPSO:
    def __init__(self, models_dir=None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "models")

        self.models = {}
        for prefix in ["rect", "circ"]:
            self.models[prefix] = {}
            for key, fname in [
                ("f0", "rf_f0.pkl"),
                ("rin", "rf_rin.pkl"),
                ("z0", "rf_z0.pkl"),
                ("qt", "rf_qt.pkl"),
                ("gain", "rf_gain.pkl"),
                ("hpbw", "rf_hpbw.pkl"),
            ]:
                mdl = joblib.load(os.path.join(models_dir, f"{prefix}_{fname}"))
                mdl.n_jobs = 1  # Single-thread inference avoids Windows threadpool overhead on small batches
                self.models[prefix][key] = mdl

        self.rect_features = [
            "Patch_Length_mm", "Patch_Width_mm", "Substrate_Thickness_mm",
            "Relative_Permittivity", "Loss_Tangent",
            "Ground_Plane_Length_mm", "Ground_Plane_Width_mm",
            "Feed_Width_mm", "Inset_Notch_Depth_mm",
            "L_W_Ratio", "Wf_h_Ratio", "y0_L_Ratio"
        ]
        self.circ_features = [
            "Patch_Radius_mm", "Substrate_Thickness_mm",
            "Relative_Permittivity", "Loss_Tangent",
            "Ground_Plane_Length_mm", "Ground_Plane_Width_mm",
            "Feed_Width_mm", "Feed_Radial_Offset_mm",
            "a_h_Ratio", "Wf_h_Ratio", "rho0_a_Ratio"
        ]

    def _build_rect_df(self, pos, er, tand):
        # pos: [L, W, h, mL, mW, Wf, y0_ratio]
        L = pos[:, 0]
        W = pos[:, 1]
        h = pos[:, 2]
        Lg = L + pos[:, 3]
        Wg = W + pos[:, 4]
        Wf = pos[:, 5]
        y0_r = pos[:, 6]
        y0 = y0_r * L
        return pd.DataFrame({
            "Patch_Length_mm": L,
            "Patch_Width_mm": W,
            "Substrate_Thickness_mm": h,
            "Relative_Permittivity": er,
            "Loss_Tangent": tand,
            "Ground_Plane_Length_mm": Lg,
            "Ground_Plane_Width_mm": Wg,
            "Feed_Width_mm": Wf,
            "Inset_Notch_Depth_mm": y0,
            "L_W_Ratio": L / W,
            "Wf_h_Ratio": Wf / h,
            "y0_L_Ratio": y0_r,
        }, columns=self.rect_features)

    def _build_circ_df(self, pos, er, tand):
        # pos: [a, h, mL, mW, Wf, rho0_ratio]
        a = pos[:, 0]
        h = pos[:, 1]
        Lg = 2.0 * a + pos[:, 2]
        Wg = 2.0 * a + pos[:, 3]
        Wf = pos[:, 4]
        rho_r = pos[:, 5]
        rho0 = rho_r * a
        return pd.DataFrame({
            "Patch_Radius_mm": a,
            "Substrate_Thickness_mm": h,
            "Relative_Permittivity": er,
            "Loss_Tangent": tand,
            "Ground_Plane_Length_mm": Lg,
            "Ground_Plane_Width_mm": Wg,
            "Feed_Width_mm": Wf,
            "Feed_Radial_Offset_mm": rho0,
            "a_h_Ratio": a / h,
            "Wf_h_Ratio": Wf / h,
            "rho0_a_Ratio": rho_r,
        }, columns=self.circ_features)

    def _predict_batch(self, prefix, df_feat):
        m = self.models[prefix]
        f0 = m["f0"].predict(df_feat)
        rin = np.maximum(m["rin"].predict(df_feat), 5.0)
        z0 = np.maximum(m["z0"].predict(df_feat), 10.0)
        qt = np.maximum(m["qt"].predict(df_feat), 5.0)
        gain = m["gain"].predict(df_feat)
        hpbw = m["hpbw"].predict(df_feat)

        gamma = np.abs((rin - z0) / (rin + z0))
        s11 = 20.0 * np.log10(np.clip(gamma, 1e-4, 0.999))

        gamma_th = 10.0 ** (-10.0 / 20.0)
        r_ratio = rin / z0
        term = ((gamma_th ** 2) * (r_ratio + 1.0) ** 2 - (r_ratio - 1.0) ** 2) / max(1.0 - gamma_th ** 2, 1e-6)
        bw = np.where(gamma >= gamma_th, 0.0, (f0 * 1000.0) * (np.sqrt(np.maximum(term, 0.0)) / qt))

        mismatch_eff = np.maximum(1.0 - gamma ** 2, 0.05)
        real_gain = gain + 10.0 * np.log10(mismatch_eff)
        return f0, s11, bw, gain, real_gain, hpbw, rin, z0

    def _evaluate_fitness(self, prefix, pos, er, tand, target_f0, target_s11, min_gain, min_bw):
        df_feat = self._build_rect_df(pos, er, tand) if prefix == "rect" else self._build_circ_df(pos, er, tand)
        f0, s11, bw, gain, real_gain, hpbw, rin, z0 = self._predict_batch(prefix, df_feat)

        freq_pen = 1800.0 * (f0 - target_f0) ** 2
        s11_pen = 10.0 * np.maximum(0.0, s11 - target_s11) ** 2
        gain_pen = 25.0 * np.maximum(0.0, min_gain - real_gain) ** 2
        bw_pen = 0.05 * np.maximum(0.0, min_bw - bw) ** 2
        area_pen = 0.0005 * (df_feat["Ground_Plane_Length_mm"].values * df_feat["Ground_Plane_Width_mm"].values)

        fitness = freq_pen + s11_pen + gain_pen + bw_pen + area_pen
        return fitness

    def optimize_candidates(
        self,
        antenna_type="Rectangular Patch",
        target_freq_ghz=3.5,
        target_s11_db=-20.0,
        min_gain_dbi=5.5,
        min_bw_mhz=50.0,
        er=2.1,
        tand=0.001,
        num_candidates=10,
        num_particles=30,
        max_iter=22,
        return_history=False
    ):
        prefix = "rect" if "Rectangular" in antenna_type else "circ"

        if prefix == "rect":
            # [L_mm, W_mm, h_mm, mL, mW, Wf_mm, y0_ratio]
            bounds = np.array([
                [17.5, 31.5],
                [22.0, 39.0],
                [0.8, 2.4],
                [12.0, 32.0],
                [12.0, 32.0],
                [2.0, 4.8],
                [0.18, 0.40],
            ])
            h_idx = 2
        else:
            # [a_mm, h_mm, mL, mW, Wf_mm, rho0_ratio]
            bounds = np.array([
                [10.0, 19.5],
                [0.8, 2.4],
                [12.0, 32.0],
                [12.0, 32.0],
                [2.0, 4.8],
                [0.22, 0.82],
            ])
            h_idx = 1

        dim = bounds.shape[0]
        thickness_slices = np.linspace(0.9, 2.3, 10)
        global_best_history = [float("inf")] * max_iter
        pool = []

        for h_val in thickness_slices:
            particles = np.random.uniform(bounds[:, 0], bounds[:, 1], (num_particles, dim))
            particles[:, h_idx] = np.clip(h_val + np.random.uniform(-0.04, 0.04, num_particles), 0.8, 2.4)
            velocities = np.random.uniform(-0.25, 0.25, (num_particles, dim))

            pbest = particles.copy()
            pbest_fit = self._evaluate_fitness(prefix, pbest, er, tand, target_freq_ghz, target_s11_db, min_gain_dbi, min_bw_mhz)
            g_idx = int(np.argmin(pbest_fit))
            gbest = pbest[g_idx].copy()
            gbest_fit = float(pbest_fit[g_idx])

            w, c1, c2 = 0.65, 1.4, 1.4
            for it in range(max_iter):
                r1 = np.random.rand(num_particles, dim)
                r2 = np.random.rand(num_particles, dim)
                velocities = w * velocities + c1 * r1 * (pbest - particles) + c2 * r2 * (gbest - particles)
                particles = np.clip(particles + velocities, bounds[:, 0], bounds[:, 1])

                fit = self._evaluate_fitness(prefix, particles, er, tand, target_freq_ghz, target_s11_db, min_gain_dbi, min_bw_mhz)
                imp = fit < pbest_fit
                pbest[imp] = particles[imp]
                pbest_fit[imp] = fit[imp]

                min_idx = int(np.argmin(pbest_fit))
                if pbest_fit[min_idx] < gbest_fit:
                    gbest = pbest[min_idx].copy()
                    gbest_fit = float(pbest_fit[min_idx])

                if gbest_fit < global_best_history[it]:
                    global_best_history[it] = gbest_fit

            for idx in np.argsort(pbest_fit)[:2]:
                pool.append((pbest[idx].copy(), float(pbest_fit[idx])))

        # Diversity filter
        pool.sort(key=lambda x: x[1])
        distinct = []
        for cand, fit in pool:
            ok = True
            for ex, _ in distinct:
                if abs(cand[h_idx] - ex[h_idx]) < 0.09 and abs(cand[0] - ex[0]) < 0.4:
                    ok = False
                    break
            if ok:
                distinct.append((cand, fit))
            if len(distinct) >= num_candidates:
                break

        if len(distinct) < num_candidates:
            for cand, fit in pool:
                if not any(np.array_equal(cand, d[0]) for d in distinct):
                    distinct.append((cand, fit))
                if len(distinct) >= num_candidates:
                    break

        rows = []
        for rank, (cand, score) in enumerate(distinct[:num_candidates], start=1):
            pos_arr = np.array([cand])
            df_feat = self._build_rect_df(pos_arr, er, tand) if prefix == "rect" else self._build_circ_df(pos_arr, er, tand)
            f0, s11, bw, gain, real_gain, hpbw, rin, z0 = self._predict_batch(prefix, df_feat)

            if prefix == "rect":
                L, W, h, mL, mW, Wf, y0_r = cand
                Lg, Wg = L + mL, W + mW
                y0 = y0_r * L
                row = {
                    "Rank": f"Candidate #{rank}",
                    "Patch_Length_mm": round(float(L), 3),
                    "Patch_Width_mm": round(float(W), 3),
                    "Substrate_Thickness_mm": round(float(h), 2),
                    "Ground_Length_mm": round(float(Lg), 2),
                    "Ground_Width_mm": round(float(Wg), 2),
                    "Feed_Width_mm": round(float(Wf), 2),
                    "Inset_Notch_mm": round(float(y0), 2),
                    "Pred_f0_GHz": round(float(f0[0]), 4),
                    "Pred_S11_dB": round(float(s11[0]), 2),
                    "Pred_BW_MHz": round(float(bw[0]), 1),
                    "Pred_Gain_dBi": round(float(real_gain[0]), 2),
                    "Pred_HPBW_deg": round(float(hpbw[0]), 1),
                    "Ground_Area_mm2": round(float(Lg * Wg), 1),
                    "Fitness_Score": round(float(score), 4),
                }
            else:
                a, h, mL, mW, Wf, rho_r = cand
                Lg, Wg = 2.0 * a + mL, 2.0 * a + mW
                rho0 = rho_r * a
                row = {
                    "Rank": f"Candidate #{rank}",
                    "Patch_Radius_mm": round(float(a), 3),
                    "Substrate_Thickness_mm": round(float(h), 2),
                    "Ground_Length_mm": round(float(Lg), 2),
                    "Ground_Width_mm": round(float(Wg), 2),
                    "Feed_Width_mm": round(float(Wf), 2),
                    "Feed_Offset_mm": round(float(rho0), 2),
                    "Pred_f0_GHz": round(float(f0[0]), 4),
                    "Pred_S11_dB": round(float(s11[0]), 2),
                    "Pred_BW_MHz": round(float(bw[0]), 1),
                    "Pred_Gain_dBi": round(float(real_gain[0]), 2),
                    "Pred_HPBW_deg": round(float(hpbw[0]), 1),
                    "Ground_Area_mm2": round(float(Lg * Wg), 1),
                    "Fitness_Score": round(float(score), 4),
                }
            rows.append(row)

        res_df = pd.DataFrame(rows)
        if return_history:
            return res_df, global_best_history
        return res_df


if __name__ == "__main__":
    pso = MultiAntennaPSO()
    print("--- Rectangular 5G C-Band (3.5 GHz, Teflon er=2.1) ---")
    r_df, r_hist = pso.optimize_candidates("Rectangular Patch", target_freq_ghz=3.5, er=2.1, tand=0.001, return_history=True)
    print(r_df[["Rank", "Patch_Length_mm", "Patch_Width_mm", "Ground_Length_mm", "Ground_Width_mm", "Pred_f0_GHz", "Pred_S11_dB", "Pred_Gain_dBi", "Pred_BW_MHz"]])
    print("\n--- Circular 5G C-Band (3.5 GHz, FR-4 er=4.4) ---")
    c_df, c_hist = pso.optimize_candidates("Circular Patch", target_freq_ghz=3.5, er=4.4, tand=0.02, return_history=True)
    print(c_df[["Rank", "Patch_Radius_mm", "Ground_Length_mm", "Ground_Width_mm", "Pred_f0_GHz", "Pred_S11_dB", "Pred_Gain_dBi", "Pred_BW_MHz"]])
