"""
Runs 3 real Ansys HFSS Student 2025 R2.4 simulations for the 5G C-Band Suite:
1. Rectangular Microstrip Patch @ 3.5 GHz
2. Circular Microstrip Patch @ 3.5 GHz
3. WR-229 Rectangular Waveguide (3.3 - 4.8 GHz)
Saves real .aedt, _3d.png, _s11.csv, and _gain.csv into hfss_real/.
"""

import os
import json
from hfss_scripts import (
    generate_rect_patch_hfss_script,
    generate_circ_patch_hfss_script,
    generate_waveguide_hfss_script,
    run_hfss_script,
)

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "hfss_real")
    os.makedirs(out_dir, exist_ok=True)

    # Save exact benchmark parameters for AI vs HFSS overlay in the UI
    specs = {
        "rect_5g": {
            "L_mm": 28.70, "W_mm": 34.40, "h_mm": 1.50, "er": 2.1, "tand": 0.001,
            "Lg_mm": 52.0, "Wg_mm": 58.0, "Wf_mm": 4.6, "y0_mm": 8.5, "f0_ghz": 3.5
        },
        "circ_5g": {
            "a_mm": 15.94, "h_mm": 2.26, "er": 2.1, "tand": 0.001,
            "Lg_mm": 48.0, "Wg_mm": 48.0, "Wf_mm": 4.5, "rho0_mm": 11.2, "f0_ghz": 3.5
        },
        "wg_5g": {
            "a_mm": 58.17, "b_mm": 29.08, "length_mm": 110.0, "er": 1.0, "f0_ghz": 3.5
        }
    }
    with open(os.path.join(out_dir, "benchmark_specs.json"), "w") as f:
        json.dump(specs, f, indent=4)

    # 1. Rectangular Patch
    print("[1/3] Running Ansys HFSS 3D simulation: Rectangular 5G C-Band Patch...")
    rect_py = os.path.join(out_dir, "run_rect_5g.py")
    with open(rect_py, "w") as f:
        f.write(generate_rect_patch_hfss_script(**specs["rect_5g"], out_dir=out_dir, prefix="rect_5g", run_solve=True))
    run_hfss_script(rect_py)
    print("  -> Rectangular Patch HFSS finished.")

    # 2. Circular Patch
    print("[2/3] Running Ansys HFSS 3D simulation: Circular 5G C-Band Patch...")
    circ_py = os.path.join(out_dir, "run_circ_5g.py")
    with open(circ_py, "w") as f:
        f.write(generate_circ_patch_hfss_script(**specs["circ_5g"], out_dir=out_dir, prefix="circ_5g", run_solve=True))
    run_hfss_script(circ_py)
    print("  -> Circular Patch HFSS finished.")

    # 3. Rectangular Waveguide
    print("[3/3] Running Ansys HFSS 3D simulation: WR-229 5G C-Band Waveguide...")
    wg_py = os.path.join(out_dir, "run_wg_5g.py")
    with open(wg_py, "w") as f:
        f.write(generate_waveguide_hfss_script(**specs["wg_5g"], out_dir=out_dir, prefix="wg_5g", run_solve=True))
    run_hfss_script(wg_py)
    print("  -> Waveguide HFSS finished.")

if __name__ == "__main__":
    main()
