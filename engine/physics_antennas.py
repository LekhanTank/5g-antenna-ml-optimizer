"""
5G C-Band (3.3 - 4.2 GHz) Physics Engine for Rectangular & Circular Microstrip Patch Antennas
Models:
- Resonant Frequency (f0)
- Return Loss (S11) & Impedance Bandwidth (-10 dB MHz & FBW %)
- Realized Gain (dBi), Directivity (dBi), Radiation Efficiency (%)
- Finite Ground Plane (Lg, Wg) Effects on Gain, Front-to-Back Ratio, and Resonance
- 2D Polar Radiation Patterns (E-plane phi=0, H-plane phi=90) & HPBW (3-dB Beamwidth)
- 3D Spherical Radiation Pattern Data
"""

import numpy as np

C_LIGHT = 3.0e8  # m/s
ETA_0 = 120.0 * np.pi  # Free-space impedance (~377 Ohm)


def _compute_feed_z0(er, h_m, wf_m):
    """Hammerstad-Jensen microstrip line characteristic impedance."""
    ratio = max(wf_m / max(h_m, 1e-5), 0.05)
    if ratio <= 1.0:
        eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) * (
            (1.0 + 12.0 / ratio) ** (-0.5) + 0.04 * (1.0 - ratio) ** 2
        )
        z0 = (60.0 / np.sqrt(eff)) * np.log(8.0 / ratio + 0.25 * ratio)
    else:
        eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) * (1.0 + 12.0 / ratio) ** (-0.5)
        z0 = (120.0 * np.pi) / (
            np.sqrt(eff) * (ratio + 1.393 + 0.667 * np.log(ratio + 1.444))
        )
    return float(z0), float(eff)


def _ground_plane_factor(L_mm, W_mm, Lg_mm, Wg_mm, f0_hz):
    """
    Models finite ground plane effects:
    - Margin relative to substrate thickness/wavelength affects back-lobe diffraction,
      effective permittivity shift, and gain roll-off when ground is undersized.
    """
    lam0_mm = (C_LIGHT / max(f0_hz, 1e8)) * 1000.0
    margin_l = max((Lg_mm - L_mm) / 2.0, 0.0)
    margin_w = max((Wg_mm - W_mm) / 2.0, 0.0)
    min_margin = min(margin_l, margin_w)
    ideal_margin = 0.22 * lam0_mm  # ~19 mm at 3.5 GHz

    # Ground completeness factor in [0.65, 1.02]
    completeness = min(min_margin / max(ideal_margin, 1.0), 1.15)
    gain_offset_db = -1.8 * np.exp(-2.8 * completeness) + 0.15 * np.tanh(completeness - 0.8)
    # Slight resonance shift when ground is tight
    freq_shift_factor = 1.0 + 0.012 * np.exp(-3.0 * completeness)
    # Front-to-back ratio (dB) improves with larger ground plane
    fbr_db = 9.0 + 11.0 * (1.0 - np.exp(-2.2 * completeness))
    return float(gain_offset_db), float(freq_shift_factor), float(fbr_db), float(completeness)


def calculate_rectangular_patch(
    L_mm, W_mm, h_mm, er=4.4, tand=0.02,
    Lg_mm=45.0, Wg_mm=50.0, Wf_mm=3.0, y0_mm=5.5,
    target_freq_ghz=3.5
):
    """
    Evaluates full RF & radiation metrics for a Rectangular Microstrip Patch Antenna.
    """
    L = L_mm * 1e-3
    W = W_mm * 1e-3
    h = h_mm * 1e-3
    Wf = Wf_mm * 1e-3
    y0 = min(max(y0_mm * 1e-3, 0.0), L * 0.48)

    # 1. Effective permittivity & fringing delta L
    er_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) * (1.0 + 12.0 * h / max(W, 1e-5)) ** (-0.5)
    dL = 0.412 * h * ((er_eff + 0.3) * (W / h + 0.264)) / ((er_eff - 0.258) * (W / h + 0.8))
    L_eff = L + 2.0 * dL

    # 2. Fundamental TM10 resonance (with finite ground adjustment)
    f0_inf = C_LIGHT / (2.0 * L_eff * np.sqrt(er_eff))
    g_gain_off, g_f_shift, fbr_db, g_comp = _ground_plane_factor(L_mm, W_mm, Lg_mm, Wg_mm, f0_inf)
    f0 = f0_inf * g_f_shift
    lam0 = C_LIGHT / f0
    k0 = 2.0 * np.pi / lam0

    # 3. Input Impedance (Balanis cavity edge resistance + inset cos^2 transformation)
    er_fac = (er ** 2) / max(er - 1.0, 0.1)
    Rin0 = 90.0 * er_fac * (L / max(W, 1e-5)) ** 2
    Rin = max(Rin0 * (np.cos(np.pi * y0 / max(L, 1e-5))) ** 2, 8.0)

    Z0, _ = _compute_feed_z0(er, h, Wf)

    # 4. Quality Factors (Radiation, Dielectric, Conductor, Total) -> Bandwidth & Efficiency
    Q_rad = max((C_LIGHT * np.sqrt(er_eff)) / (4.0 * f0 * h), 8.0)
    Q_d = 1.0 / max(tand, 1e-4)
    # Copper conductivity sigma = 5.8e7 S/m
    Rs = np.sqrt((np.pi * f0 * 4e-7 * np.pi) / 5.8e7)
    Q_c = h * np.sqrt(np.pi * f0 * 4e-7 * np.pi * 5.8e7)
    Q_t = 1.0 / (1.0 / Q_rad + 1.0 / Q_d + 1.0 / max(Q_c, 10.0))

    eta_rad = Q_t / Q_rad
    # Surface wave loss factor increases with thicker/higher-er substrates
    eta_sw = max(1.0 - 0.12 * (k0 * h) * np.sqrt(er), 0.72)
    efficiency = float(np.clip(eta_rad * eta_sw, 0.35, 0.96))

    # 5. Reflection Coefficient S11 at resonance & target
    gamma_0 = abs((Rin - Z0) / (Rin + Z0))
    s11_min_db = float(20.0 * np.log10(max(gamma_0, 1e-4)))

    f_t = target_freq_ghz * 1e9
    df_t = (f_t - f0) / f0
    Zin_t = Rin / (1.0 + 2.0j * Q_t * df_t)
    gamma_t = abs((Zin_t - Z0) / (Zin_t + Z0))
    s11_target_db = float(20.0 * np.log10(np.clip(gamma_t, 1e-4, 0.999)))

    # 6. Exact -10 dB Impedance Bandwidth from VSWR=2 / reflection formula
    # |Gamma| <= 10^(-0.5) = 0.316228
    gamma_th = 10.0 ** (-10.0 / 20.0)
    if gamma_0 >= gamma_th:
        bw_mhz = 0.0
    else:
        # Solve |(Rin/(1+j2Qt*df) - Z0)/(Rin/(1+j2Qt*df) + Z0)| = gamma_th
        r_ratio = Rin / Z0
        # Exact analytical bandwidth width for series/parallel RLC around f0:
        term = ((gamma_th ** 2) * (r_ratio + 1.0) ** 2 - (r_ratio - 1.0) ** 2) / max(1.0 - gamma_th ** 2, 1e-6)
        bw_frac = (np.sqrt(max(term, 0.0)) / Q_t)
        bw_mhz = float((f0 * bw_frac) / 1e6)
    fbw_pct = float((bw_mhz * 1e6 / f0) * 100.0)

    # 7. Directivity & Realized Gain (dBi)
    # Two-slot cavity directivity formula (Balanis): D ~ 6.2 to 8.5 dBi depending on W/lam0 and er
    D_lin = 4.0 * (1.15 + 1.1 * (W / lam0)) * (1.0 - 0.04 * (er - 2.1))
    D_lin = float(np.clip(D_lin, 4.2, 8.8))
    D_dbi = float(10.0 * np.log10(D_lin))

    mismatch_eff = max(1.0 - gamma_0 ** 2, 0.05)
    ieee_gain_dbi = float(D_dbi + 10.0 * np.log10(efficiency) + g_gain_off)
    G_real_dbi = float(ieee_gain_dbi + 10.0 * np.log10(mismatch_eff))

    # 8. Half-Power Beamwidth (HPBW) from E & H-plane pattern
    _, _, _, hpbw_e, hpbw_h = generate_rectangular_radiation_pattern(
        L_mm, W_mm, h_mm, er, f0 / 1e9, G_real_dbi, fbr_db
    )

    return {
        "antenna_type": "Rectangular Patch",
        "f0_GHz": float(f0 / 1e9),
        "S11_target_dB": s11_target_db,
        "S11_min_dB": s11_min_db,
        "Bandwidth_MHz": bw_mhz,
        "FBW_pct": fbw_pct,
        "Gain_dBi": ieee_gain_dbi,
        "Realized_Gain_dBi": G_real_dbi,
        "Directivity_dBi": D_dbi,
        "Efficiency_pct": float(efficiency * 100.0),
        "HPBW_E_deg": float(hpbw_e),
        "HPBW_H_deg": float(hpbw_h),
        "HPBW_Avg_deg": float(0.5 * (hpbw_e + hpbw_h)),
        "FBR_dB": fbr_db,
        "Rin_Ohm": float(Rin),
        "Z0_Ohm": Z0,
        "er_eff": float(er_eff),
        "delta_L_mm": float(dL * 1000.0),
        "L_eff_mm": float(L_eff * 1000.0),
        "Q_total": float(Q_t),
        "ground_completeness": g_comp,
    }


def calculate_circular_patch(
    a_mm, h_mm, er=4.4, tand=0.02,
    Lg_mm=45.0, Wg_mm=45.0, Wf_mm=3.0, rho0_mm=5.0,
    target_freq_ghz=3.5
):
    """
    Evaluates full RF & radiation metrics for a Circular Microstrip Patch Antenna (TM110 mode).
    Uses Balanis Eq. (14-64) to (14-70) with effective radius a_eff and Bessel J1 cavity model.
    """
    a = a_mm * 1e-3
    h = h_mm * 1e-3
    Wf = Wf_mm * 1e-3
    rho0 = min(max(rho0_mm * 1e-3, 0.2e-3), a * 0.95)

    # 1. Effective radius due to fringing fields (Balanis Eq. 14-66)
    fringe_term = (2.0 * h / (np.pi * a * er)) * (np.log((np.pi * a) / (2.0 * h)) + 1.7726)
    a_eff = a * np.sqrt(max(1.0 + fringe_term, 1.0))

    # 2. Fundamental TM110 Resonant Frequency (chi'_11 = 1.84118)
    chi_11 = 1.84118
    f0_inf = (chi_11 * C_LIGHT) / (2.0 * np.pi * a_eff * np.sqrt(er))
    g_gain_off, g_f_shift, fbr_db, g_comp = _ground_plane_factor(2.0 * a_mm, 2.0 * a_mm, Lg_mm, Wg_mm, f0_inf)
    f0 = f0_inf * g_f_shift
    lam0 = C_LIGHT / f0
    k0 = 2.0 * np.pi / lam0

    # 3. Edge Conductance & Input Resistance Transformation (Bessel J1)
    # Approximate radiation conductance G_rad for TM110 circular patch
    k0a = k0 * a_eff
    G_rad = ((k0a ** 2) / 480.0) * (1.0 - 0.12 * (k0 * h) ** 2)
    # Dielectric & conductor conductances
    Q_rad = max((C_LIGHT * np.sqrt(er)) / (4.0 * f0 * h) * 1.05, 10.0)
    Q_d = 1.0 / max(tand, 1e-4)
    Q_c = h * np.sqrt(np.pi * f0 * 4e-7 * np.pi * 5.8e7)
    Q_t = 1.0 / (1.0 / Q_rad + 1.0 / Q_d + 1.0 / max(Q_c, 10.0))

    eta_rad = Q_t / Q_rad
    eta_sw = max(1.0 - 0.12 * (k0 * h) * np.sqrt(er), 0.72)
    efficiency = float(np.clip(eta_rad * eta_sw, 0.35, 0.96))

    # Edge resistance Rin0 (~250-450 Ohm depending on er and h)
    Rin0 = (110.0 * (er / 2.2) ** 0.75) * (1.0 + 0.15 * (0.02 / max(h / lam0, 0.005)))
    # J1(x) approximation inside Bessel cavity: Rin(rho0) = Rin0 * (J1(k*rho0) / J1(k*a))^2
    # Since k*a = 1.84118, use scipy.special.j1 or accurate polynomial
    from scipy.special import j1
    k_cav = chi_11 / max(a_eff, 1e-5)
    ratio_j1 = (j1(k_cav * rho0) / max(j1(chi_11), 1e-5)) ** 2
    Rin = max(float(Rin0 * ratio_j1), 8.0)

    Z0, _ = _compute_feed_z0(er, h, Wf)

    # 4. S11 at resonance & target
    gamma_0 = abs((Rin - Z0) / (Rin + Z0))
    s11_min_db = float(20.0 * np.log10(max(gamma_0, 1e-4)))

    f_t = target_freq_ghz * 1e9
    df_t = (f_t - f0) / f0
    Zin_t = Rin / (1.0 + 2.0j * Q_t * df_t)
    gamma_t = abs((Zin_t - Z0) / (Zin_t + Z0))
    s11_target_db = float(20.0 * np.log10(np.clip(gamma_t, 1e-4, 0.999)))

    # 5. -10 dB Bandwidth
    gamma_th = 10.0 ** (-10.0 / 20.0)
    if gamma_0 >= gamma_th:
        bw_mhz = 0.0
    else:
        r_ratio = Rin / Z0
        term = ((gamma_th ** 2) * (r_ratio + 1.0) ** 2 - (r_ratio - 1.0) ** 2) / max(1.0 - gamma_th ** 2, 1e-6)
        bw_mhz = float((f0 * (np.sqrt(max(term, 0.0)) / Q_t)) / 1e6)
    fbw_pct = float((bw_mhz * 1e6 / f0) * 100.0)

    # 6. Directivity & Realized Gain (Circular patch slightly more symmetric E/H HPBW)
    D_lin = 4.2 * (1.05 + 0.9 * (2.0 * a_eff / lam0)) * (1.0 - 0.035 * (er - 2.1))
    D_lin = float(np.clip(D_lin, 4.5, 9.0))
    D_dbi = float(10.0 * np.log10(D_lin))

    mismatch_eff = max(1.0 - gamma_0 ** 2, 0.05)
    ieee_gain_dbi = float(D_dbi + 10.0 * np.log10(efficiency) + g_gain_off)
    G_real_dbi = float(ieee_gain_dbi + 10.0 * np.log10(mismatch_eff))

    _, _, _, hpbw_e, hpbw_h = generate_circular_radiation_pattern(
        a_mm, h_mm, er, f0 / 1e9, G_real_dbi, fbr_db
    )

    return {
        "antenna_type": "Circular Patch",
        "f0_GHz": float(f0 / 1e9),
        "S11_target_dB": s11_target_db,
        "S11_min_dB": s11_min_db,
        "Bandwidth_MHz": bw_mhz,
        "FBW_pct": fbw_pct,
        "Gain_dBi": ieee_gain_dbi,
        "Realized_Gain_dBi": G_real_dbi,
        "Directivity_dBi": D_dbi,
        "Efficiency_pct": float(efficiency * 100.0),
        "HPBW_E_deg": float(hpbw_e),
        "HPBW_H_deg": float(hpbw_h),
        "HPBW_Avg_deg": float(0.5 * (hpbw_e + hpbw_h)),
        "FBR_dB": fbr_db,
        "Rin_Ohm": float(Rin),
        "Z0_Ohm": Z0,
        "a_eff_mm": float(a_eff * 1000.0),
        "Q_total": float(Q_t),
        "ground_completeness": g_comp,
    }


def generate_s11_sweep_from_metrics(f0_ghz, Rin, Z0, Q_t, f_start_ghz=3.0, f_stop_ghz=4.4, points=141):
    """Generates wideband S11(f) response curve from cavity circuit parameters."""
    f0 = f0_ghz * 1e9
    freqs = np.linspace(f_start_ghz * 1e9, f_stop_ghz * 1e9, points)
    s11_vals = []
    for f in freqs:
        df = (f - f0) / f0
        Zin = Rin / (1.0 + 2.0j * Q_t * df)
        gamma = abs((Zin - Z0) / (Zin + Z0))
        s11_vals.append(float(20.0 * np.log10(np.clip(gamma, 1e-4, 0.999))))
    return freqs / 1e9, np.array(s11_vals)


def _compute_hpbw(theta_deg, gain_db):
    """Computes -3 dB Half-Power Beamwidth in the forward hemisphere (-90 to +90 deg)."""
    mask = (theta_deg >= -90) & (theta_deg <= 90)
    th = theta_deg[mask]
    g = gain_db[mask]
    peak = np.max(g)
    above = th[g >= peak - 3.0]
    if len(above) >= 2:
        return float(above[-1] - above[0])
    return 80.0


def generate_rectangular_radiation_pattern(L_mm, W_mm, h_mm, er, f0_ghz, peak_gain_dbi, fbr_db=15.0):
    """
    Computes E-plane (phi=0) and H-plane (phi=90) radiation pattern (theta in [-180, 180])
    using Balanis two-slot cavity radiation equations + finite ground plane back-lobe envelope.
    """
    lam_mm = (C_LIGHT / (f0_ghz * 1e9)) * 1000.0
    k0 = 2.0 * np.pi / lam_mm
    theta_deg = np.linspace(-180.0, 180.0, 181)
    theta = np.deg2rad(theta_deg)

    # E-plane (phi=0): array factor of two slots separated by L_eff
    L_eff_mm = L_mm + 0.8 * h_mm
    e_slot = np.sinc((k0 * h_mm * np.sin(theta)) / (2.0 * np.pi))
    e_af = np.cos(0.5 * k0 * L_eff_mm * np.sin(theta))
    e_pat = np.abs(e_slot * e_af)

    # H-plane (phi=90): single slot radiation along W
    h_slot = np.sinc((k0 * W_mm * np.sin(theta)) / (2.0 * np.pi))
    h_pat = np.abs(np.cos(theta) * h_slot)

    # Apply finite ground plane front-to-back attenuation for |theta| > 90 deg
    back_atten = 10.0 ** (-fbr_db / 20.0)
    back_mask = np.abs(theta_deg) > 90.0
    # Smooth transition around 90 deg
    scale_back = np.where(back_mask, back_atten + (1.0 - back_atten) * np.exp(-((np.abs(theta_deg) - 90.0) / 18.0) ** 2), 1.0)

    e_pat = np.maximum(e_pat * scale_back, 1e-3)
    h_pat = np.maximum(h_pat * scale_back, 1e-3)

    e_db = peak_gain_dbi + 20.0 * np.log10(e_pat / np.max(e_pat))
    h_db = peak_gain_dbi + 20.0 * np.log10(h_pat / np.max(h_pat))

    hpbw_e = _compute_hpbw(theta_deg, e_db)
    hpbw_h = _compute_hpbw(theta_deg, h_db)
    return theta_deg, e_db, h_db, hpbw_e, hpbw_h


def generate_circular_radiation_pattern(a_mm, h_mm, er, f0_ghz, peak_gain_dbi, fbr_db=15.0):
    """
    Computes E-plane and H-plane radiation pattern for Circular Patch TM110 mode
    using Bessel functions J0 and J2 (Balanis Eq. 14-75, 14-76).
    """
    from scipy.special import j0, jn
    lam_mm = (C_LIGHT / (f0_ghz * 1e9)) * 1000.0
    k0 = 2.0 * np.pi / lam_mm
    theta_deg = np.linspace(-180.0, 180.0, 181)
    theta = np.deg2rad(theta_deg)
    arg = k0 * a_mm * np.sin(theta)

    # E-plane: J0 - J2
    e_pat = np.abs(j0(arg) - jn(2, arg))
    # H-plane: cos(theta) * (J0 + J2)
    h_pat = np.abs(np.cos(theta) * (j0(arg) + jn(2, arg)))

    back_atten = 10.0 ** (-fbr_db / 20.0)
    back_mask = np.abs(theta_deg) > 90.0
    scale_back = np.where(back_mask, back_atten + (1.0 - back_atten) * np.exp(-((np.abs(theta_deg) - 90.0) / 18.0) ** 2), 1.0)

    e_pat = np.maximum(e_pat * scale_back, 1e-3)
    h_pat = np.maximum(h_pat * scale_back, 1e-3)

    e_db = peak_gain_dbi + 20.0 * np.log10(e_pat / np.max(e_pat))
    h_db = peak_gain_dbi + 20.0 * np.log10(h_pat / np.max(h_pat))

    hpbw_e = _compute_hpbw(theta_deg, e_db)
    hpbw_h = _compute_hpbw(theta_deg, h_db)
    return theta_deg, e_db, h_db, hpbw_e, hpbw_h


def generate_3d_radiation_surface(theta_deg, e_db, h_db):
    """
    Constructs a 3D spherical radiation pattern mesh (X, Y, Z, Gain_dBi)
    by interpolating E-plane and H-plane directivity across azimuth phi in [0, 360].
    """
    mask_fwd = theta_deg >= 0.0
    th_1d = np.deg2rad(theta_deg[mask_fwd])  # 0 to pi
    e_half = e_db[mask_fwd]
    h_half = h_db[mask_fwd]

    # Convert to linear normalized amplitude (shifted so floor is 0)
    floor_db = -20.0
    e_norm = np.maximum(e_half - floor_db, 0.5)
    h_norm = np.maximum(h_half - floor_db, 0.5)

    phi_1d = np.linspace(0.0, 2.0 * np.pi, 73)
    TH, PHI = np.meshgrid(th_1d, phi_1d)

    # Blend E-plane (cos^2 phi) and H-plane (sin^2 phi)
    E_grid = np.tile(e_norm, (len(phi_1d), 1))
    H_grid = np.tile(h_norm, (len(phi_1d), 1))
    R = E_grid * (np.cos(PHI) ** 2) + H_grid * (np.sin(PHI) ** 2)

    E_db_grid = np.tile(e_half, (len(phi_1d), 1))
    H_db_grid = np.tile(h_half, (len(phi_1d), 1))
    G_db = E_db_grid * (np.cos(PHI) ** 2) + H_db_grid * (np.sin(PHI) ** 2)

    X = R * np.sin(TH) * np.cos(PHI)
    Y = R * np.sin(TH) * np.sin(PHI)
    Z = R * np.cos(TH)
    return X, Y, Z, G_db
