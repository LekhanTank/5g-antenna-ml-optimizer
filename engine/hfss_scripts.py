"""
Ansys HFSS IronPython Script Generator & Runner
Generates complete, executable HFSS 3D modeling & simulation scripts for:
1. Rectangular Microstrip Patch Antenna (with Inset Notch & Ground Plane Lg x Wg)
2. Circular Microstrip Patch Antenna (with Inset Feed & Ground Plane Lg x Wg)
3. Rectangular Metallic Waveguide (with Wave Ports 1 & 2)

Also provides a helper to execute scripts headless/batch via local ansysedtsv.exe.
"""

import os
import subprocess

DEFAULT_AEDT_EXE = os.environ.get("AEDT_EXE", "")


def generate_rect_patch_hfss_script(
    L_mm, W_mm, h_mm, er=2.1, tand=0.001,
    Lg_mm=50.0, Wg_mm=54.0, Wf_mm=4.5, y0_mm=8.5,
    f0_ghz=3.5, out_dir=".", prefix="rect_5g",
    run_solve=True
):
    """Generates IronPython script to build, capture 3D view, and solve a Rectangular Patch in Ansys HFSS."""
    out_dir_esc = out_dir.replace("\\", "/")
    gap_mm = max(Wf_mm * 0.45, 0.9)
    slot_w_total = Wf_mm + 2.0 * gap_mm
    y0_eff = min(max(y0_mm, 0.5), L_mm * 0.45)
    feed_len = Lg_mm / 2.0 - L_mm / 2.0 + y0_eff
    pad = 22.0

    solve_block = ""
    if run_solve:
        solve_block = f'''
    oAnalysis = oDesign.GetModule("AnalysisSetup")
    oAnalysis.InsertSetup("HfssDriven", [
        "NAME:Setup1",
        "AdaptMultipleFreqs:=", False,
        "Frequency:=", "{f0_ghz}GHz",
        "MaxDeltaS:=", 0.03,
        "MaximumPasses:=", 7,
        "MinimumPasses:=", 1,
        "MinimumConvergedPasses:=", 1,
        "PercentRefinement:=", 30,
        "IsEnabled:=", True
    ])
    oAnalysis.InsertFrequencySweep("Setup1", [
        "NAME:Sweep",
        "IsEnabled:=", True,
        "RangeType:=", "LinearCount",
        "RangeStart:=", "3.0GHz",
        "RangeEnd:=", "4.2GHz",
        "RangeCount:=", 61,
        "Type:=", "Interpolating",
        "SaveFields:=", False,
        "SaveRadFields:=", False,
        "InterpTolerance:=", 0.5,
        "InterpMaxSolns:=", 100
    ])
    oDesign.AnalyzeAll()
    oRad = oDesign.GetModule("RadField")
    oRad.InsertFarFieldSphereSetup([
        "NAME:Infinite Sphere1",
        "UseCustomRadiationSurface:=", False,
        "CSDefinition:=", "Theta-Phi",
        "Polarization:=", "Linear",
        "ThetaStart:=", "-180deg",
        "ThetaStop:=", "180deg",
        "ThetaStep:=", "5deg",
        "PhiStart:=", "0deg",
        "PhiStop:=", "90deg",
        "PhiStep:=", "90deg",
        "UseLocalCS:=", False
    ])
    oReport = oDesign.GetModule("ReportSetup")
    oReport.CreateReport("S11_Plot", "Modal Solution Data", "Rectangular Plot", "Setup1 : Sweep",
        ["Domain:=", "Sweep"], ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", ["dB(S(1,1))"]])
    oReport.ExportToFile("S11_Plot", "{out_dir_esc}/{prefix}_s11.csv")

    oReport.CreateReport("Gain_Plot", "Far Fields", "Radiation Pattern", "Setup1 : LastAdaptive",
        ["Context:=", "Infinite Sphere1"],
        ["Theta:=", ["All"], "Phi:=", ["0deg", "90deg"], "Freq:=", ["{f0_ghz}GHz"]],
        ["Theta Component:=", "Theta", "Mag Component:=", ["dB(GainTotal)"]])
    oReport.ExportToFile("Gain_Plot", "{out_dir_esc}/{prefix}_gain.csv")
    oProject.Save()
'''

    script = f'''import os
import traceback

log_path = "{out_dir_esc}/{prefix}_hfss_log.txt"
def log(msg):
    with open(log_path, "a") as f:
        f.write(str(msg) + "\\n")

try:
    oDesktop.RestoreWindow()
    oProject = oDesktop.NewProject()
    oProject.InsertDesign("HFSS", "{prefix}", "DrivenModal", "")
    oDesign = oProject.SetActiveDesign("{prefix}")
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oBoundary = oDesign.GetModule("BoundarySetup")
    oDef = oProject.GetDefinitionManager()

    mat_name = "Custom_Sub_{prefix}"
    if not oDef.DoesMaterialExist(mat_name):
        oDef.AddMaterial([
            "NAME:" + mat_name,
            "CoordinateSystemType:=", "Cartesian",
            "BulkOrSurfaceType:=", 1,
            ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
            "permittivity:=", "{er}",
            "dielectric_loss_tangent:=", "{tand}"
        ])

    # 1. Ground Plane (Lg x Wg)
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wg_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "0mm",
         "Width:=", "{Wg_mm}mm", "Height:=", "{Lg_mm}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "GroundPlane", "Color:=", "(180 115 40)", "Transparency:=", 0,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oBoundary.AssignPerfectE(["NAME:PerfE_Ground", "Objects:=", ["GroundPlane"], "InfGroundPlane:=", False])

    # 2. Dielectric Substrate
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "{-Wg_mm/2.0}mm", "YPosition:=", "{-Lg_mm/2.0}mm", "ZPosition:=", "0mm",
         "XSize:=", "{Wg_mm}mm", "YSize:=", "{Lg_mm}mm", "ZSize:=", "{h_mm}mm"],
        ["NAME:Attributes", "Name:=", "Substrate", "Color:=", "(16 185 129)", "Transparency:=", 0.55,
         "MaterialValue:=", "\\"" + mat_name + "\\"", "SolveInside:=", True]
    )

    # 3. Radiating Patch + Inset Slot Cutout + Feedline
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-W_mm/2.0}mm", "YStart:=", "{-L_mm/2.0}mm", "ZStart:=", "{h_mm}mm",
         "Width:=", "{W_mm}mm", "Height:=", "{L_mm}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "Patch", "Color:=", "(245 158 11)", "Transparency:=", 0,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-slot_w_total/2.0}mm", "YStart:=", "{-L_mm/2.0}mm", "ZStart:=", "{h_mm}mm",
         "Width:=", "{slot_w_total}mm", "Height:=", "{y0_eff}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "InsetCut", "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.Subtract(
        ["NAME:Selections", "Blank Parts:=", "Patch", "Tool Parts:=", "InsetCut"],
        ["NAME:SubtractParameters", "KeepOriginals:=", False]
    )

    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wf_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "{h_mm}mm",
         "Width:=", "{Wf_mm}mm", "Height:=", "{feed_len}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "FeedLine", "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.Unite(["NAME:Selections", "Selections:=", "Patch,FeedLine"], ["NAME:UniteParameters", "KeepOriginals:=", False])
    oBoundary.AssignPerfectE(["NAME:PerfE_Patch", "Objects:=", ["Patch"], "InfGroundPlane:=", False])

    # 4. 50-Ohm Lumped Port
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wf_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "0mm",
         "Width:=", "{h_mm}mm", "Height:=", "{Wf_mm}mm", "WhichAxis:=", "Y"],
        ["NAME:Attributes", "Name:=", "PortRect", "Color:=", "(239 68 68)", "Transparency:=", 0.1,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oBoundary.AssignLumpedPort([
        "NAME:1", "Objects:=", ["PortRect"], "DoDeembed:=", False, "RenormalizeAllTerminals:=", True,
        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
            ["NAME:IntLine", "Start:=", ["0mm", "{-Lg_mm/2.0}mm", "0mm"], "End:=", ["0mm", "{-Lg_mm/2.0}mm", "{h_mm}mm"]],
            "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
        "ShowReporterFilter:=", False, "ReporterFilter:=", True, "Impedance:=", "50ohm"
    ])

    # 5. Airbox & Radiation Boundary
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "{-Wg_mm/2.0 - pad}mm", "YPosition:=", "{-Lg_mm/2.0 - pad}mm", "ZPosition:=", "{-pad}mm",
         "XSize:=", "{Wg_mm + 2*pad}mm", "YSize:=", "{Lg_mm + 2*pad}mm", "ZSize:=", "{h_mm + 2*pad}mm"],
        ["NAME:Attributes", "Name:=", "AirBox", "Color:=", "(180 220 255)", "Transparency:=", 0.93,
         "MaterialValue:=", "\\"air\\"", "SolveInside:=", True]
    )
    oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"], "IsFssReference:=", False, "IsForPML:=", False])

    oProject.SaveAs("{out_dir_esc}/{prefix}.aedt", True)
    oEditor.FitAll()
    try:
        oEditor.ExportModelImageToFile("{out_dir_esc}/{prefix}_3d.png", 1200, 900,
            ["NAME:SaveImageParams", "ShowAxis:=", "True", "ShowGrid:=", "False", "ShowRuler:=", "True",
             "ShowRegion:=", "Default", "Selections:=", "", "FieldPlotSelections:=", ""])
    except Exception as e:
        log("Image warning: " + str(e))
{solve_block}
    log("SUCCESS")
except Exception as e:
    log("ERROR: " + str(e))
    log(traceback.format_exc())
'''
    return script


def generate_circ_patch_hfss_script(
    a_mm, h_mm, er=2.1, tand=0.001,
    Lg_mm=50.0, Wg_mm=50.0, Wf_mm=4.2, rho0_mm=10.5,
    f0_ghz=3.5, out_dir=".", prefix="circ_5g",
    run_solve=True
):
    """Generates IronPython script to build, capture 3D view, and solve a Circular Patch in Ansys HFSS."""
    out_dir_esc = out_dir.replace("\\", "/")
    gap_mm = max(Wf_mm * 0.45, 0.9)
    slot_w_total = Wf_mm + 2.0 * gap_mm
    inset_depth = max(a_mm - rho0_mm, 1.0)
    inset_y_top = -rho0_mm
    feed_len = Lg_mm / 2.0 + inset_y_top
    pad = 22.0

    solve_block = ""
    if run_solve:
        solve_block = f'''
    oAnalysis = oDesign.GetModule("AnalysisSetup")
    oAnalysis.InsertSetup("HfssDriven", [
        "NAME:Setup1",
        "AdaptMultipleFreqs:=", False,
        "Frequency:=", "{f0_ghz}GHz",
        "MaxDeltaS:=", 0.03,
        "MaximumPasses:=", 7,
        "MinimumPasses:=", 1,
        "MinimumConvergedPasses:=", 1,
        "PercentRefinement:=", 30,
        "IsEnabled:=", True
    ])
    oAnalysis.InsertFrequencySweep("Setup1", [
        "NAME:Sweep",
        "IsEnabled:=", True,
        "RangeType:=", "LinearCount",
        "RangeStart:=", "3.0GHz",
        "RangeEnd:=", "4.2GHz",
        "RangeCount:=", 61,
        "Type:=", "Interpolating",
        "SaveFields:=", False,
        "SaveRadFields:=", False,
        "InterpTolerance:=", 0.5,
        "InterpMaxSolns:=", 100
    ])
    oDesign.AnalyzeAll()
    oRad = oDesign.GetModule("RadField")
    oRad.InsertFarFieldSphereSetup([
        "NAME:Infinite Sphere1",
        "UseCustomRadiationSurface:=", False,
        "CSDefinition:=", "Theta-Phi",
        "Polarization:=", "Linear",
        "ThetaStart:=", "-180deg",
        "ThetaStop:=", "180deg",
        "ThetaStep:=", "5deg",
        "PhiStart:=", "0deg",
        "PhiStop:=", "90deg",
        "PhiStep:=", "90deg",
        "UseLocalCS:=", False
    ])
    oReport = oDesign.GetModule("ReportSetup")
    oReport.CreateReport("S11_Plot", "Modal Solution Data", "Rectangular Plot", "Setup1 : Sweep",
        ["Domain:=", "Sweep"], ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", ["dB(S(1,1))"]])
    oReport.ExportToFile("S11_Plot", "{out_dir_esc}/{prefix}_s11.csv")

    oReport.CreateReport("Gain_Plot", "Far Fields", "Radiation Pattern", "Setup1 : LastAdaptive",
        ["Context:=", "Infinite Sphere1"],
        ["Theta:=", ["All"], "Phi:=", ["0deg", "90deg"], "Freq:=", ["{f0_ghz}GHz"]],
        ["Theta Component:=", "Theta", "Mag Component:=", ["dB(GainTotal)"]])
    oReport.ExportToFile("Gain_Plot", "{out_dir_esc}/{prefix}_gain.csv")
    oProject.Save()
'''

    script = f'''import os
import traceback

log_path = "{out_dir_esc}/{prefix}_hfss_log.txt"
def log(msg):
    with open(log_path, "a") as f:
        f.write(str(msg) + "\\n")

try:
    oDesktop.RestoreWindow()
    oProject = oDesktop.NewProject()
    oProject.InsertDesign("HFSS", "{prefix}", "DrivenModal", "")
    oDesign = oProject.SetActiveDesign("{prefix}")
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oBoundary = oDesign.GetModule("BoundarySetup")
    oDef = oProject.GetDefinitionManager()

    mat_name = "Custom_Sub_{prefix}"
    if not oDef.DoesMaterialExist(mat_name):
        oDef.AddMaterial([
            "NAME:" + mat_name,
            "CoordinateSystemType:=", "Cartesian",
            "BulkOrSurfaceType:=", 1,
            ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
            "permittivity:=", "{er}",
            "dielectric_loss_tangent:=", "{tand}"
        ])

    # 1. Ground Plane
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wg_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "0mm",
         "Width:=", "{Wg_mm}mm", "Height:=", "{Lg_mm}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "GroundPlane", "Color:=", "(180 115 40)", "Transparency:=", 0,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oBoundary.AssignPerfectE(["NAME:PerfE_Ground", "Objects:=", ["GroundPlane"], "InfGroundPlane:=", False])

    # 2. Dielectric Substrate
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "{-Wg_mm/2.0}mm", "YPosition:=", "{-Lg_mm/2.0}mm", "ZPosition:=", "0mm",
         "XSize:=", "{Wg_mm}mm", "YSize:=", "{Lg_mm}mm", "ZSize:=", "{h_mm}mm"],
        ["NAME:Attributes", "Name:=", "Substrate", "Color:=", "(16 185 129)", "Transparency:=", 0.55,
         "MaterialValue:=", "\\"" + mat_name + "\\"", "SolveInside:=", True]
    )

    # 3. Circular Patch + Inset Cut + Feedline
    oEditor.CreateCircle(
        ["NAME:CircleParameters", "IsCovered:=", True,
         "XCenter:=", "0mm", "YCenter:=", "0mm", "ZCenter:=", "{h_mm}mm",
         "Radius:=", "{a_mm}mm", "WhichAxis:=", "Z", "NumSegments:=", "0"],
        ["NAME:Attributes", "Name:=", "Patch", "Color:=", "(245 158 11)", "Transparency:=", 0,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-slot_w_total/2.0}mm", "YStart:=", "{-a_mm - 1.0}mm", "ZStart:=", "{h_mm}mm",
         "Width:=", "{slot_w_total}mm", "Height:=", "{inset_depth + 1.0}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "InsetCut", "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.Subtract(
        ["NAME:Selections", "Blank Parts:=", "Patch", "Tool Parts:=", "InsetCut"],
        ["NAME:SubtractParameters", "KeepOriginals:=", False]
    )

    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wf_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "{h_mm}mm",
         "Width:=", "{Wf_mm}mm", "Height:=", "{feed_len}mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "FeedLine", "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.Unite(["NAME:Selections", "Selections:=", "Patch,FeedLine"], ["NAME:UniteParameters", "KeepOriginals:=", False])
    oBoundary.AssignPerfectE(["NAME:PerfE_Patch", "Objects:=", ["Patch"], "InfGroundPlane:=", False])

    # 4. Lumped Port
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-Wf_mm/2.0}mm", "YStart:=", "{-Lg_mm/2.0}mm", "ZStart:=", "0mm",
         "Width:=", "{h_mm}mm", "Height:=", "{Wf_mm}mm", "WhichAxis:=", "Y"],
        ["NAME:Attributes", "Name:=", "PortRect", "Color:=", "(239 68 68)", "Transparency:=", 0.1,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oBoundary.AssignLumpedPort([
        "NAME:1", "Objects:=", ["PortRect"], "DoDeembed:=", False, "RenormalizeAllTerminals:=", True,
        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
            ["NAME:IntLine", "Start:=", ["0mm", "{-Lg_mm/2.0}mm", "0mm"], "End:=", ["0mm", "{-Lg_mm/2.0}mm", "{h_mm}mm"]],
            "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
        "ShowReporterFilter:=", False, "ReporterFilter:=", True, "Impedance:=", "50ohm"
    ])

    # 5. Airbox & Radiation
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "{-Wg_mm/2.0 - pad}mm", "YPosition:=", "{-Lg_mm/2.0 - pad}mm", "ZPosition:=", "{-pad}mm",
         "XSize:=", "{Wg_mm + 2*pad}mm", "YSize:=", "{Lg_mm + 2*pad}mm", "ZSize:=", "{h_mm + 2*pad}mm"],
        ["NAME:Attributes", "Name:=", "AirBox", "Color:=", "(180 220 255)", "Transparency:=", 0.93,
         "MaterialValue:=", "\\"air\\"", "SolveInside:=", True]
    )
    oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"], "IsFssReference:=", False, "IsForPML:=", False])

    oProject.SaveAs("{out_dir_esc}/{prefix}.aedt", True)
    oEditor.FitAll()
    try:
        oEditor.ExportModelImageToFile("{out_dir_esc}/{prefix}_3d.png", 1200, 900,
            ["NAME:SaveImageParams", "ShowAxis:=", "True", "ShowGrid:=", "False", "ShowRuler:=", "True",
             "ShowRegion:=", "Default", "Selections:=", "", "FieldPlotSelections:=", ""])
    except Exception as e:
        log("Image warning: " + str(e))
{solve_block}
    log("SUCCESS")
except Exception as e:
    log("ERROR: " + str(e))
    log(traceback.format_exc())
'''
    return script


def generate_waveguide_hfss_script(
    a_mm=58.17, b_mm=29.08, length_mm=120.0, er=1.0,
    f0_ghz=3.5, out_dir=".", prefix="wg_5g",
    run_solve=True
):
    """Generates IronPython script to build and solve a 5G C-Band Rectangular Waveguide in Ansys HFSS."""
    out_dir_esc = out_dir.replace("\\", "/")
    solve_block = ""
    if run_solve:
        solve_block = f'''
    oAnalysis = oDesign.GetModule("AnalysisSetup")
    oAnalysis.InsertSetup("HfssDriven", [
        "NAME:Setup1", "AdaptMultipleFreqs:=", False, "Frequency:=", "{f0_ghz}GHz",
        "MaxDeltaS:=", 0.02, "MaximumPasses:=", 6, "MinimumPasses:=", 1, "MinimumConvergedPasses:=", 1,
        "PercentRefinement:=", 30, "IsEnabled:=", True
    ])
    oAnalysis.InsertFrequencySweep("Setup1", [
        "NAME:Sweep", "IsEnabled:=", True, "RangeType:=", "LinearCount",
        "RangeStart:=", "2.2GHz", "RangeEnd:=", "4.8GHz", "RangeCount:=", 61,
        "Type:=", "Interpolating", "SaveFields:=", False, "SaveRadFields:=", False,
        "InterpTolerance:=", 0.5, "InterpMaxSolns:=", 100
    ])
    oDesign.AnalyzeAll()
    oReport = oDesign.GetModule("ReportSetup")
    oReport.CreateReport("S_Params", "Modal Solution Data", "Rectangular Plot", "Setup1 : Sweep",
        ["Domain:=", "Sweep"], ["Freq:=", ["All"]],
        ["X Component:=", "Freq", "Y Component:=", ["dB(S(1,1))", "dB(S(2,1))"]])
    oReport.ExportToFile("S_Params", "{out_dir_esc}/{prefix}_sparams.csv")
    oProject.Save()
'''

    script = f'''import os
import traceback

log_path = "{out_dir_esc}/{prefix}_hfss_log.txt"
def log(msg):
    with open(log_path, "a") as f:
        f.write(str(msg) + "\\n")

try:
    oDesktop.RestoreWindow()
    oProject = oDesktop.NewProject()
    oProject.InsertDesign("HFSS", "{prefix}", "DrivenModal", "")
    oDesign = oProject.SetActiveDesign("{prefix}")
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oBoundary = oDesign.GetModule("BoundarySetup")
    oDef = oProject.GetDefinitionManager()

    mat_name = "air"
    if abs({er} - 1.0) > 0.01:
        mat_name = "Custom_WG_{prefix}"
        if not oDef.DoesMaterialExist(mat_name):
            oDef.AddMaterial([
                "NAME:" + mat_name, "CoordinateSystemType:=", "Cartesian", "BulkOrSurfaceType:=", 1,
                ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]], "permittivity:=", "{er}"
            ])

    # Waveguide Inner Cavity (Background is PEC in HFSS)
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "{-a_mm/2.0}mm", "YPosition:=", "0mm", "ZPosition:=", "0mm",
         "XSize:=", "{a_mm}mm", "YSize:=", "{length_mm}mm", "ZSize:=", "{b_mm}mm"],
        ["NAME:Attributes", "Name:=", "WaveguideCavity", "Color:=", "(56 189 248)", "Transparency:=", 0.45,
         "MaterialValue:=", "\\"" + mat_name + "\\"", "SolveInside:=", True]
    )

    # Wave Port 1 (Y = 0) & Wave Port 2 (Y = length)
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-a_mm/2.0}mm", "YStart:=", "0mm", "ZStart:=", "0mm",
         "Width:=", "{b_mm}mm", "Height:=", "{a_mm}mm", "WhichAxis:=", "Y"],
        ["NAME:Attributes", "Name:=", "Port1", "Color:=", "(239 68 68)", "Transparency:=", 0.3,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "{-a_mm/2.0}mm", "YStart:=", "{length_mm}mm", "ZStart:=", "0mm",
         "Width:=", "{b_mm}mm", "Height:=", "{a_mm}mm", "WhichAxis:=", "Y"],
        ["NAME:Attributes", "Name:=", "Port2", "Color:=", "(59 130 246)", "Transparency:=", 0.3,
         "MaterialValue:=", "\\"vacuum\\"", "SolveInside:=", True]
    )

    oBoundary.AssignWavePort(["NAME:1", "Objects:=", ["Port1"], "NumModes:=", 1, "UseLineModeAlignment:=", False,
        "DoDeembed:=", False, "RenormalizeAllTerminals:=", True,
        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", False, "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
        "ShowReporterFilter:=", False, "ReporterFilter:=", True])
    oBoundary.AssignWavePort(["NAME:2", "Objects:=", ["Port2"], "NumModes:=", 1, "UseLineModeAlignment:=", False,
        "DoDeembed:=", False, "RenormalizeAllTerminals:=", True,
        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", False, "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
        "ShowReporterFilter:=", False, "ReporterFilter:=", True])

    oProject.SaveAs("{out_dir_esc}/{prefix}.aedt", True)
    oEditor.FitAll()
    try:
        oEditor.ExportModelImageToFile("{out_dir_esc}/{prefix}_3d.png", 1200, 900,
            ["NAME:SaveImageParams", "ShowAxis:=", "True", "ShowGrid:=", "False", "ShowRuler:=", "True",
             "ShowRegion:=", "Default", "Selections:=", "", "FieldPlotSelections:=", ""])
    except Exception as e:
        log("Image warning: " + str(e))
{solve_block}
    log("SUCCESS")
except Exception as e:
    log("ERROR: " + str(e))
    log(traceback.format_exc())
'''
    return script


def run_hfss_script(script_path, aedt_exe=DEFAULT_AEDT_EXE):
    """Execute an IronPython script inside Ansys Electronics Desktop."""
    if not aedt_exe or not os.path.exists(aedt_exe):
        raise FileNotFoundError("Set AEDT_EXE to the path of ansysedtsv.exe to run HFSS locally.")
    work_dir = os.path.dirname(aedt_exe)
    cmd = [
        "powershell", "-Command",
        f'Start-Process -FilePath "{aedt_exe}" -ArgumentList \'-RunScriptAndExit "{script_path}"\' -WorkingDirectory "{work_dir}" -Wait'
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return res.returncode == 0
