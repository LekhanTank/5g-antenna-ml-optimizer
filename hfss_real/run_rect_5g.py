import os
import traceback

out_dir = (os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()).replace("\\", "/")
log_path = out_dir + "/rect_5g_hfss_log.txt"
def log(msg):
    with open(log_path, "a") as f:
        f.write(str(msg) + "\n")

try:
    oDesktop.RestoreWindow()
    oProject = oDesktop.NewProject()
    oProject.InsertDesign("HFSS", "rect_5g", "DrivenModal", "")
    oDesign = oProject.SetActiveDesign("rect_5g")
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oBoundary = oDesign.GetModule("BoundarySetup")
    oDef = oProject.GetDefinitionManager()

    mat_name = "Custom_Sub_rect_5g"
    if not oDef.DoesMaterialExist(mat_name):
        oDef.AddMaterial([
            "NAME:" + mat_name,
            "CoordinateSystemType:=", "Cartesian",
            "BulkOrSurfaceType:=", 1,
            ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
            "permittivity:=", "2.1",
            "dielectric_loss_tangent:=", "0.001"
        ])

    # 1. Ground Plane (Lg x Wg)
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "-29.0mm", "YStart:=", "-26.0mm", "ZStart:=", "0mm",
         "Width:=", "58.0mm", "Height:=", "52.0mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "GroundPlane", "Color:=", "(180 115 40)", "Transparency:=", 0,
         "MaterialValue:=", "\"vacuum\"", "SolveInside:=", True]
    )
    oBoundary.AssignPerfectE(["NAME:PerfE_Ground", "Objects:=", ["GroundPlane"], "InfGroundPlane:=", False])

    # 2. Dielectric Substrate
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "-29.0mm", "YPosition:=", "-26.0mm", "ZPosition:=", "0mm",
         "XSize:=", "58.0mm", "YSize:=", "52.0mm", "ZSize:=", "1.5mm"],
        ["NAME:Attributes", "Name:=", "Substrate", "Color:=", "(16 185 129)", "Transparency:=", 0.55,
         "MaterialValue:=", "\"" + mat_name + "\"", "SolveInside:=", True]
    )

    # 3. Radiating Patch + Inset Slot Cutout + Feedline
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "-17.2mm", "YStart:=", "-14.35mm", "ZStart:=", "1.5mm",
         "Width:=", "34.4mm", "Height:=", "28.7mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "Patch", "Color:=", "(245 158 11)", "Transparency:=", 0,
         "MaterialValue:=", "\"vacuum\"", "SolveInside:=", True]
    )
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "-4.369999999999999mm", "YStart:=", "-14.35mm", "ZStart:=", "1.5mm",
         "Width:=", "8.739999999999998mm", "Height:=", "8.5mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "InsetCut", "MaterialValue:=", "\"vacuum\"", "SolveInside:=", True]
    )
    oEditor.Subtract(
        ["NAME:Selections", "Blank Parts:=", "Patch", "Tool Parts:=", "InsetCut"],
        ["NAME:SubtractParameters", "KeepOriginals:=", False]
    )

    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "-2.3mm", "YStart:=", "-26.0mm", "ZStart:=", "1.5mm",
         "Width:=", "4.6mm", "Height:=", "20.15mm", "WhichAxis:=", "Z"],
        ["NAME:Attributes", "Name:=", "FeedLine", "MaterialValue:=", "\"vacuum\"", "SolveInside:=", True]
    )
    oEditor.Unite(["NAME:Selections", "Selections:=", "Patch,FeedLine"], ["NAME:UniteParameters", "KeepOriginals:=", False])
    oBoundary.AssignPerfectE(["NAME:PerfE_Patch", "Objects:=", ["Patch"], "InfGroundPlane:=", False])

    # 4. 50-Ohm Lumped Port
    oEditor.CreateRectangle(
        ["NAME:RectangleParameters", "IsCovered:=", True,
         "XStart:=", "-2.3mm", "YStart:=", "-26.0mm", "ZStart:=", "0mm",
         "Width:=", "1.5mm", "Height:=", "4.6mm", "WhichAxis:=", "Y"],
        ["NAME:Attributes", "Name:=", "PortRect", "Color:=", "(239 68 68)", "Transparency:=", 0.1,
         "MaterialValue:=", "\"vacuum\"", "SolveInside:=", True]
    )
    oBoundary.AssignLumpedPort([
        "NAME:1", "Objects:=", ["PortRect"], "DoDeembed:=", False, "RenormalizeAllTerminals:=", True,
        ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True,
            ["NAME:IntLine", "Start:=", ["0mm", "-26.0mm", "0mm"], "End:=", ["0mm", "-26.0mm", "1.5mm"]],
            "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
        "ShowReporterFilter:=", False, "ReporterFilter:=", True, "Impedance:=", "50ohm"
    ])

    # 5. Airbox & Radiation Boundary
    oEditor.CreateBox(
        ["NAME:BoxParameters",
         "XPosition:=", "-51.0mm", "YPosition:=", "-48.0mm", "ZPosition:=", "-22.0mm",
         "XSize:=", "102.0mm", "YSize:=", "96.0mm", "ZSize:=", "45.5mm"],
        ["NAME:Attributes", "Name:=", "AirBox", "Color:=", "(180 220 255)", "Transparency:=", 0.93,
         "MaterialValue:=", "\"air\"", "SolveInside:=", True]
    )
    oBoundary.AssignRadiation(["NAME:Rad1", "Objects:=", ["AirBox"], "IsFssReference:=", False, "IsForPML:=", False])

    oProject.SaveAs(out_dir + "/rect_5g.aedt", True)
    oEditor.FitAll()
    try:
        oEditor.ExportModelImageToFile(out_dir + "/rect_5g_3d.png", 1200, 900,
            ["NAME:SaveImageParams", "ShowAxis:=", "True", "ShowGrid:=", "False", "ShowRuler:=", "True",
             "ShowRegion:=", "Default", "Selections:=", "", "FieldPlotSelections:=", ""])
    except Exception as e:
        log("Image warning: " + str(e))

    oAnalysis = oDesign.GetModule("AnalysisSetup")
    oAnalysis.InsertSetup("HfssDriven", [
        "NAME:Setup1",
        "AdaptMultipleFreqs:=", False,
        "Frequency:=", "3.5GHz",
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
    oReport.ExportToFile("S11_Plot", out_dir + "/rect_5g_s11.csv")

    oReport.CreateReport("Gain_Plot", "Far Fields", "Radiation Pattern", "Setup1 : LastAdaptive",
        ["Context:=", "Infinite Sphere1"],
        ["Theta:=", ["All"], "Phi:=", ["0deg", "90deg"], "Freq:=", ["3.5GHz"]],
        ["Theta Component:=", "Theta", "Mag Component:=", ["dB(GainTotal)"]])
    oReport.ExportToFile("Gain_Plot", out_dir + "/rect_5g_gain.csv")
    oProject.Save()

    log("SUCCESS")
except Exception as e:
    log("ERROR: " + str(e))
    log(traceback.format_exc())
