"""START HERE: edit the paths and settings below, then run this file.

From the repository root after installing the package:
    python examples/run_simulation.py

This is a research-only example. No particle transport occurs until
compute_dose() is called (or no transport at all if you select PREPARE_ONLY).
Copy this file to examples/run_simulation.local.py for your private paths.
"""
from pathlib import Path
from flashmc import MCsquareSimulation

# All example paths start at the repository root, regardless of terminal location.
ROOT = Path(__file__).resolve().parents[1]

# Change these to your own file names or absolute paths.
CT = ROOT / "data/water_phantom/CT"  # Folder containing one DICOM CT series
PLAN = ROOT / "data/water_phantom/150MeV_Test.dcm"  # RT Ion Plan (RP), not RD
BDL = ROOT / "machine/ProBeam360.txt"  # Your commissioned BDL file
CALIBRATION = ROOT / "machine/Scanner"  # HU-density and HU-material calibration

# Optional inputs. Leave None to use the default/no-override behavior.
MATERIALS = None  # Custom MCsquare Materials directory, or bundled library
EXECUTABLE = None  # Custom compatible MCsquare executable, or OpenTPS bundled executable
RTSTRUCT = None  # DICOM RT Structure Set (required if using ROI_NAME)
ROI_NAME = None  # Exact ROI name; None keeps the complete CT unchanged
CT_SERIES_UID = None  # Use when CT folder contains more than one series

# Choose any valid simulation name and output filename stem.
# The output directory MUST be new to avoid overwriting previous simulations.
SIMULATION_NAME = "Water_Phantom_150MeV"
OUTPUT_DIRECTORY = ROOT / "runs/Water_150MeV_001"
OUTPUT_NAME = "Dose_150MeV"  # No extension: automatically adds .npy/.mhd/.raw/.dcm
LET_OUTPUT_NAME = None  # Default with custom dose name: Dose_150MeV_LET
PREPARE_ONLY = False  # True: generate native inputs but do NOT simulate


def main():
    simulation = MCsquareSimulation(
        name=SIMULATION_NAME,
        ct_path=CT,
        plan_path=PLAN,
        bdl_path=BDL,
        calibration_path=CALIBRATION,
        materials_path=MATERIALS,
        executable_path=EXECUTABLE,
        rtstruct_path=RTSTRUCT,
        overwrite_outside_roi=ROI_NAME,
        ct_series_uid=CT_SERIES_UID,
        ct_format="dicom",  # Or "mhd" for an axial LPS MHD CT with a manual plan
        plan_format="dicom",  # Or "manual" for a JSON spot plan
        output_dir=OUTPUT_DIRECTORY,
        output_name=OUTPUT_NAME,
        let_output_name=LET_OUTPUT_NAME,
        export_rt_dose=True,  # Set False for a manual plan (no original RT Ion Plan)
    )

    # Simulation settings. These are examples, not a commissioned configuration.
    simulation.configure(
        primaries=10_000_000,             # Simulated primary histories, not delivered protons
        uncertainty_percent=0.0,          # 0 = fixed history count; 2.0 = target 2%
        compute_uncertainty=True,          # Required if setting a target
        scoring_spacing_mm=(2, 2, 2),     # Dose grid x,y,z in mm; None = CT resolution
        scoring_size=None,                # Optional explicit x,y,z number of voxels
        scoring_origin_mm=None,           # Optional LPS center of first dose voxel
        threads=0,                        # 0 = engine-selected number of CPU threads
        seed=0,                           # Set positive integer to select a seed
        max_primaries=0,                  # Engine default limit
        max_simulation_minutes=0,         # Engine default time limit
        dose_to_water="OnlineSPR",        # "Disabled" = dose-to-medium
        dose_scope="course",              # "fraction" = single-fraction physical dose
        nuclear_interactions=True,
        secondary_protons=True,
        secondary_deuterons=True,
        secondary_alphas=True,
        compute_let=False,                # True to also export LET
        export_materials=False,           # True to request native density/material maps
    )

    if PREPARE_ONLY:
        # Use a separate folder so you can prepare first and run later.
        directory = simulation.prepare(output_dir=OUTPUT_DIRECTORY.with_name(OUTPUT_DIRECTORY.name + "_prepare"))
        print(f"Native MCsquare inputs prepared in {directory}")
        return

    # MCsquare runs here. The result contains the calibrated physical dose (Gy).
    result = simulation.compute_dose()
    print(f"Dose array shape (z,y,x): {result.dose_gy.shape}")
    print(f"Dose voxel spacing (x,y,z), mm: {result.dose.grid.spacing}")
    for kind, path in result.files.items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
