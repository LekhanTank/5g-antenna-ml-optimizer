"""
Waveguide & Antenna Taxonomy Engine for 5G C-Band (3.3 - 4.2 GHz)
Covers:
- Rectangular Metallic Waveguide (TE_mn / TM_mn cutoff, guided wavelength, wave impedance)
- Circular Metallic Waveguide (TE_11, TM_01, TE_21 Bessel roots)
- Substrate Integrated Waveguide (SIW) with effective width equation (Xu & Wu)
- Comprehensive Reference Catalog of Antenna & Waveguide Types
"""

import numpy as np

C_LIGHT = 3.0e8
ETA_0 = 120.0 * np.pi


def analyze_rectangular_waveguide(a_mm, b_mm, er=1.0, freq_ghz=3.5):
    """Computes propagation parameters for a Rectangular Waveguide (broad wall a, narrow wall b)."""
    a = a_mm * 1e-3
    b = b_mm * 1e-3
    f = freq_ghz * 1e9

    # Cutoff frequencies for key modes
    def fc_mode(m, n):
        return (C_LIGHT / (2.0 * np.sqrt(er))) * np.sqrt((m / a) ** 2 + (n / b) ** 2)

    fc_te10 = fc_mode(1, 0)
    fc_te20 = fc_mode(2, 0)
    fc_te01 = fc_mode(0, 1)
    fc_te11 = fc_mode(1, 1)

    propagates_te10 = f > fc_te10
    single_mode = (f > fc_te10) and (f < min(fc_te20, fc_te01))

    if propagates_te10:
        lam_0 = C_LIGHT / (f * np.sqrt(er))
        lam_c = 2.0 * a
        lam_g = lam_0 / np.sqrt(1.0 - (fc_te10 / f) ** 2)
        z_te = (ETA_0 / np.sqrt(er)) / np.sqrt(1.0 - (fc_te10 / f) ** 2)
        vp = (C_LIGHT / np.sqrt(er)) / np.sqrt(1.0 - (fc_te10 / f) ** 2)
        vg = (C_LIGHT / np.sqrt(er)) * np.sqrt(1.0 - (fc_te10 / f) ** 2)
    else:
        lam_g = float("inf")
        z_te = 0.0
        vp = 0.0
        vg = 0.0

    # Recommended C-band WR-229 equivalent range: [1.25 * fc_10, 1.9 * fc_10]
    rec_min_ghz = (1.25 * fc_te10) / 1e9
    rec_max_ghz = (min(1.90 * fc_te10, min(fc_te20, fc_te01) * 0.95)) / 1e9

    return {
        "type": "Rectangular Waveguide",
        "fc_TE10_GHz": float(fc_te10 / 1e9),
        "fc_TE20_GHz": float(fc_te20 / 1e9),
        "fc_TE01_GHz": float(fc_te01 / 1e9),
        "fc_TE11_GHz": float(fc_te11 / 1e9),
        "propagates_TE10": bool(propagates_te10),
        "single_mode_clean": bool(single_mode),
        "lambda_g_mm": float(lam_g * 1000.0) if np.isfinite(lam_g) else None,
        "wave_impedance_Ohm": float(z_te),
        "phase_velocity_c": float(vp / C_LIGHT),
        "group_velocity_c": float(vg / C_LIGHT),
        "recommended_band_GHz": (round(float(rec_min_ghz), 3), round(float(rec_max_ghz), 3)),
    }


def analyze_circular_waveguide(radius_mm, er=1.0, freq_ghz=3.5):
    """Computes dominant TE11 and higher TM01/TE21 modes for a Circular Waveguide."""
    r = radius_mm * 1e-3
    f = freq_ghz * 1e9

    # Bessel derivative / zero roots
    chi_p11 = 1.84118  # TE11 (dominant)
    chi_01 = 2.40483   # TM01
    chi_p21 = 3.05424  # TE21

    fc_te11 = (chi_p11 * C_LIGHT) / (2.0 * np.pi * r * np.sqrt(er))
    fc_tm01 = (chi_01 * C_LIGHT) / (2.0 * np.pi * r * np.sqrt(er))
    fc_te21 = (chi_p21 * C_LIGHT) / (2.0 * np.pi * r * np.sqrt(er))

    propagates = f > fc_te11
    single_mode = (f > fc_te11) and (f < fc_tm01)

    if propagates:
        lam_0 = C_LIGHT / (f * np.sqrt(er))
        lam_g = lam_0 / np.sqrt(1.0 - (fc_te11 / f) ** 2)
        z_te = (ETA_0 / np.sqrt(er)) / np.sqrt(1.0 - (fc_te11 / f) ** 2)
    else:
        lam_g = float("inf")
        z_te = 0.0

    return {
        "type": "Circular Waveguide",
        "fc_TE11_GHz": float(fc_te11 / 1e9),
        "fc_TM01_GHz": float(fc_tm01 / 1e9),
        "fc_TE21_GHz": float(fc_te21 / 1e9),
        "propagates_TE11": bool(propagates),
        "single_mode_clean": bool(single_mode),
        "lambda_g_mm": float(lam_g * 1000.0) if np.isfinite(lam_g) else None,
        "wave_impedance_Ohm": float(z_te),
        "recommended_band_GHz": (round(float(1.10 * fc_te11 / 1e9), 3), round(float(0.95 * fc_tm01 / 1e9), 3)),
    }


def analyze_siw_waveguide(w_siw_mm, d_via_mm, p_via_mm, h_mm, er=3.55, freq_ghz=3.5):
    """
    Substrate Integrated Waveguide (SIW) using Xu & Wu empirical effective width formula:
    W_eff = W_siw - 1.08 * (d^2 / p) + 0.1 * (d^2 / W_siw)
    """
    w_eff_mm = w_siw_mm - 1.08 * (d_via_mm ** 2) / max(p_via_mm, 0.2) + 0.1 * (d_via_mm ** 2) / max(w_siw_mm, 1.0)
    w_eff_mm = max(w_eff_mm, 2.0)

    rect_res = analyze_rectangular_waveguide(w_eff_mm, h_mm, er=er, freq_ghz=freq_ghz)
    leakage_ok = (p_via_mm <= 2.0 * d_via_mm) and (d_via_mm <= w_siw_mm / 5.0)
    rect_res["type"] = "Substrate Integrated Waveguide (SIW)"
    rect_res["W_eff_mm"] = round(float(w_eff_mm), 3)
    rect_res["leakage_rule_passed"] = bool(leakage_ok)
    return rect_res


def get_antenna_waveguide_catalog():
    """Returns structured reference database of Antenna Types and Waveguide Topologies."""
    return [
        {
            "Category": "Planar Patch",
            "Name": "Rectangular Microstrip Patch",
            "Operating Bands": "Sub-6 GHz (2.4 / 3.5 GHz), mmWave",
            "Typical Gain": "5 - 8 dBi",
            "Bandwidth": "2% - 6% (Narrowband)",
            "Feed Mechanism": "Inset Microstrip / Probe / Aperture",
            "Key Application": "5G C-Band Base Stations, Wi-Fi, GPS"
        },
        {
            "Category": "Planar Patch",
            "Name": "Circular Microstrip Patch",
            "Operating Bands": "Sub-6 GHz (3.5 GHz), L/S/C-Band",
            "Typical Gain": "5.5 - 8.2 dBi",
            "Bandwidth": "3% - 7%",
            "Feed Mechanism": "Coaxial Probe / Inset Microstrip",
            "Key Application": "Circular Polarization Arrays, Satellite, 5G"
        },
        {
            "Category": "Planar / Wideband",
            "Name": "Slotted / DGS Patch Antenna",
            "Operating Bands": "Multi-band 5G (3.5 + 5.8 GHz)",
            "Typical Gain": "5 - 7.5 dBi",
            "Bandwidth": "8% - 20%",
            "Feed Mechanism": "Microstrip with U/H-Slot or DGS",
            "Key Application": "Broadband 5G Terminals & IoT Nodes"
        },
        {
            "Category": "End-Fire / UWB",
            "Name": "Vivaldi (Tapered Slot) Antenna",
            "Operating Bands": "2 GHz - 40+ GHz (UWB)",
            "Typical Gain": "8 - 14 dBi",
            "Bandwidth": "> 100% (Ultra-Wideband)",
            "Feed Mechanism": "Microstrip-to-Slotline Balun",
            "Key Application": "5G/6G ISAC Radar & Wideband Arrays"
        },
        {
            "Category": "Compact Mobile",
            "Name": "PIFA (Planar Inverted-F)",
            "Operating Bands": "700 MHz - 6 GHz",
            "Typical Gain": "2 - 4 dBi",
            "Bandwidth": "6% - 12%",
            "Feed Mechanism": "Probe Feed + Shorting Pin",
            "Key Application": "Smartphones, Wearables, Smart Meters"
        },
        {
            "Category": "Waveguide",
            "Name": "Rectangular Metallic Waveguide (e.g. WR-229)",
            "Operating Bands": "3.3 - 4.9 GHz (C-Band) up to THz",
            "Typical Gain": "High Power Handling (N/A feed)",
            "Bandwidth": "40% - 50% (TE10 single-mode)",
            "Feed Mechanism": "Coax-to-Waveguide / Wave Port",
            "Key Application": "High-Power Radar, Base Station Backhaul, Horn Feeds"
        },
        {
            "Category": "Waveguide",
            "Name": "Circular Metallic Waveguide",
            "Operating Bands": "C-Band to mmWave",
            "Typical Gain": "Supports Dual Polarization (TE11)",
            "Bandwidth": "25% - 35%",
            "Feed Mechanism": "Orthomode Transducer / Coax Probe",
            "Key Application": "Satellite Feeds, Rotating Radar Joints"
        },
        {
            "Category": "Waveguide",
            "Name": "Substrate Integrated Waveguide (SIW)",
            "Operating Bands": "3.5 GHz - 140 GHz (5G/6G)",
            "Typical Gain": "6 - 16 dBi (Slot Array)",
            "Bandwidth": "15% - 30%",
            "Feed Mechanism": "Tapered Microstrip-to-SIW Transition",
            "Key Application": "Low-Loss Planar 5G mmWave & 6G Front-Ends"
        },
    ]
