# MCsquare dose computation

Research-only, headless equivalent of the final **Dose Computation** workflow in OpenTPS. Supply an existing PBS proton plan and CT, choose the machine BDL and CT calibration, set Monte Carlo options, and compute a 3D physical dose. No plan optimization, DVH, gamma analysis, RayStation dose comparison, or ridge-filter design is included. The latter can call this package later.

**Status:** prototype. The Python wrapper is unit-tested with a fake calculator; actual MCsquare transport, DICOM export interoperability, commissioned BDLs, range shifters and the real OpenTPS dependency have not been exercised in the development environment. Do not use for clinical decisions or patient treatment. Use synthetic/de-identified phantoms and validate geometry, calibration, absolute dose, and settings before research use.

## Setup (Windows)

Use the Python 3.12 environment where you run OpenTPS 3.0.1, or create a new one:

```powershell
conda create -n flashmc python=3.12
conda activate flashmc
python -m pip install -e ".[engine,test]"
```

Run from the extracted repository root. The `engine` extra pins `opentps-core==3.0.1` (Python 3.12). The GUI is not required. The package targets the corresponding source API and uses the MCsquare binaries bundled with OpenTPS by default. Follow OpenTPS installation instructions if native libraries or runtime components are missing. A compatible standalone MCsquare executable can be selected instead, but must accept the same config format and outputs; this path is also unvalidated.

## Quick start: use the Python class

The simplest approach is to copy `examples/run_simulation.py` to
`examples/run_simulation.local.py`, edit the input paths and settings at the
top and run it:

```powershell
python examples/run_simulation.local.py
```

It is intentionally commented so you can use it as a starting point without
reading the internal package. Alternatively, create your own Python script:

```python
from flashmc import MCsquareSimulation

simulation = MCsquareSimulation(
    name="Ridge_Filter_Test_01",                          # Descriptive run label
    ct_path="D:/Phantoms/Water40cm/",                      # DICOM CT directory
    plan_path="D:/Plans/150MeV_Test.dcm",                  # DICOM RT Ion Plan
    bdl_path="D:/BeamModels/ProBeam360.txt",               # Your BDL
    calibration_path="D:/Calibration/",                   # Scanner folder
    output_dir="D:/Results/Test01/",                      # Must be a new folder
    output_name="Dose_150MeV",                            # Filename WITHOUT extension
)

simulation.configure(
    primaries=10_000_000,         # Simulated primary histories
    uncertainty_percent=0.0,     # 2.0 means a 2% target
    scoring_spacing_mm=(2, 2, 2),
    compute_let=True,
)

# Optional: prepare inputs for inspection; use a DIFFERENT folder.
# simulation.prepare(output_dir="D:/Results/Prepare01/")

result = simulation.compute_dose()
dose = result.dose_gy             # NumPy array, [z,y,x], physical Gy
print(result.files["dose_mhd"])   # Absolute path to the dose image
print(result.files["rt_dose"])    # DICOM RT Dose (if enabled)
```

You can name your input files and folders however you want. The selected CT
directory is scanned for DICOM CT instances, regardless of their filenames.
The RT Ion Plan and BDL paths point directly to their files. The calibration
folder still needs the files and structure that your OpenTPS version expects.

`configure()` accepts every field in the parameter table below and can be
called repeatedly. Optional constructor arguments are documented in the
class docstring and the commented example. For example, set
`rtstruct_path` and `overwrite_outside_roi` to enable outside-ROI
replacement, `materials_path` for a custom library, or
`executable_path` for a compatible external MCsquare executable.

On Windows, the wrapper launches OpenTPS's prepared `MCsquare_win.exe`
directly (without CMD), including when the run directory is a mapped
network drive or UNC path containing spaces. Immediately before direct
execution, the five native input paths and output-directory path in
`config.txt` are made relative to the run folder, because MCsquare's
text parser splits paths at whitespace. The same prepared files are
used; no beam or scoring parameters change. Native stdout/stderr is saved
to `engine.log` in the run directory. Workstation policies still apply;
network-drive execution must be authorized and tested on the target host.
If a run fails, choose a fresh output directory for the next attempt.

For another run, change the input attributes (for example,
`simulation.plan_path = "D:/Plans/AnotherPlan.dcm"`) and use a new output directory:

```python
result2 = simulation.compute_dose(
    output_dir="D:/Results/Test02/",
    output_name="Dose_SecondPlan",
    name="Ridge_Filter_Test_02",
)
```

The per-call overrides do not permanently change the object's defaults.
The class uses the exact same underlying calculation path as the JSON runner.
You can still use the JSON and CLI workflows described below.

### Troubleshooting: CT and RT Ion Plan PatientID must match

By default, the reader requires nonempty matching PatientID, StudyInstanceUID
and FrameOfReferenceUID values. The diagnostic now reports which of these tags
match, differ or are missing without logging the actual PatientID.

For an independently verified **synthetic research phantom only**, if the
CT and RT Ion Plan refer to the same phantom and are aligned, you can add
the following keyword arguments to the existing `MCsquareSimulation(...)`
call in your local example:

```python
allow_phantom_patient_id_mismatch=True,
export_rt_dose=False,  # Replace the existing export_rt_dose=True line.
```

In a JSON case, add `"allow_phantom_patient_id_mismatch": true` inside
`input`, and set `"export_rt_dose": false` inside `output`.
The default remains strict. This exception never permits a mismatch or missing
value in the study or frame UID, does not alter input DICOM files, and does
not prove physical alignment. The tag-match results and explicit opt-in
are recorded in `run.json`. Linked DICOM RT Dose export is blocked whenever
PatientID is inconsistent; MHD/RAW and NumPy physical dose remain available.
To export a linked RT Dose, use a correctly matched CT and plan with consistent
identifiers. Do not use this exception for patients or clinical decisions.

First use `PREPARE_ONLY = True` in your local example to inspect the generated
native inputs. After checking geometry, MU, BDL and calibration, set it back to
False to simulate.

### Troubleshooting: Unsupported accessory: LateralSpreadingDevices

RayStation may export the X/Y PBS nozzle magnets as lateral spreading devices.
For synthetic phantom research with a BDL independently confirmed to be
commissioned for the exact machine/nozzle, add this keyword in your
local `MCsquareSimulation(...)` call:

```python
allow_bdl_scanning_magnets=True,
```

For JSON use `"allow_bdl_scanning_magnets": true` inside `input`.
The importer accepts only two devices with IDs MagnetX/MagnetY and type
MAGNET, explicit initial IN settings, no nonzero material thickness and no
changing declared geometry. It requires positive finite BDL SMX/SMY.
MCsquare models the commissioned beam optics and planned spot positions;
the magnets are not separately simulated as a magnetic field or material.
The option is not proof that the selected BDL is commissioned correctly.
A run records the matching-BDL attestation in `run.json`.
Scatterers or other unsupported accessories remain rejected. Never use this
option for an unknown nozzle configuration or clinical decisions. Validate
off-axis spot profiles and absolute dose against reference measurements before
using the calculated distributions in research.

References: [RayStation v2025 DICOM conformance](https://www.raysearchlabs.com/contentassets/254bfaf16de54a99a2ece381d4022aae/rsl-d-rs-v2025-dcs-en-1.0-2025-04-10-raystation-v2025-dicom-conformance-statement.pdf);
[MCsquare commissioning](https://www.openmcsquare.org/documentation_commissioning.html).

## 1. Put files into local folders

```text
mcsquare-dose-computation/
  data/water_phantom/CT/       # all DICOM CT slices from one series
  data/water_phantom/RP.dcm    # matching RT Ion Plan, not RD
  data/water_phantom/RS.dcm    # optional structure set
  machine/BDL.txt              # machine-specific commissioned beam model
  machine/Scanner/             # CT-to-density and material calibration
      HU_Density_Conversion.txt
      HU_Material_Conversion.txt
  examples/raystation.case.json
```

The CT reader automatically converts stored voxel values to HU from RescaleSlope/Intercept. Calibration then determines transport densities and material compositions. `Scanner` can also be a supported RayStation calibration folder as recognized by OpenTPS. To explicitly use the current OpenTPS default scanner, set `"scanner": "opentps_default"` (not recommended for absolute agreement unless that is the desired calibration). `materials: null` selects the built-in MCsquare material library; set it to a local directory when supplying a compatible custom library. No BDL, CT, scanner calibration or proprietary files are distributed here. Check the commissioned calibration's material at the water phantom HU; do not assume the default curve represents water exactly.

## 2. Configure and run

Copy `examples/raystation.case.json` to `examples/raystation.case.local.json` and edit file paths and settings. Relative input and output paths in the JSON are relative to the JSON file. In the Python class, constructor paths are relative to the working directory at construction; per-call output-directory overrides are relative to the working directory at the time of the call. Use forward slashes or doubled backslashes in Windows JSON paths. New output directories are mandatory to avoid overwriting a previous run.

```powershell
# Generate CT.mhd, PlanPencil.txt, config.txt, bdl.txt, scanner and materials.
# Does not run particle transport.
python -m flashmc prepare examples/raystation.case.local.json --output-dir runs/prepare_001

# Compute final 3D dose (new output folder).
python -m flashmc run examples/raystation.case.local.json --output-dir runs/dose_001 --output-name Dose_150MeV --name Water150
```

`prepare` is particularly useful to inspect native files before running a full simulation. The generated inputs, native outputs and final physical-dose exports stay in that run folder. With the bundled runner, console output appears in the terminal and native progress stays in `Outputs/`; for custom executable mode `engine.log` also captures console output. Inspect `run.json` for completion status and reported uncertainty, where available.

## 3. Parameters

These are the main controls in the `simulation` section. Omitted settings use defaults.

| Key | Default | Meaning |
|---|---|---|
| `primaries` | 10000000 | Initial number of primary histories for final dose, not delivered proton count |
| `uncertainty_percent` | 0 | Target statistical uncertainty in percent; 2 means 2%, zero disables adaptive target |
| `scoring_spacing_mm` | null | XYZ voxel spacing; null uses CT spacing |
| `scoring_size` | null | XYZ number of voxels; otherwise derived from CT bounds |
| `scoring_origin_mm` | null | LPS center of first dose voxel; otherwise derived from CT voxel edges |
| `threads` | 0 | MCsquare automatic thread selection |
| `seed` | 0 | Native MCsquare default RNG behavior; positive seed for repeatability |
| `max_primaries` | 0 | Native maximum history limit; 0 uses engine convention |
| `max_simulation_minutes` | 0 | Native time limit; 0 uses engine convention |
| `compute_uncertainty` | true | Compute statistical uncertainty |
| `dose_to_water` | `OnlineSPR` | OpenTPS final dose default; `Disabled` gives dose-to-medium, `PostProcessing` alternative |
| `dose_scope` | `course` | Total planned physical dose; `fraction` returns one fraction |
| `nuclear_interactions` | true | Enable nuclear interactions |
| `secondary_protons`, `secondary_deuterons`, `secondary_alphas` | true | Secondary particle transport |
| `energy_cut_mev`, `max_step_cm` | 0.5, 0.2 | Native proton transport cut and step limit |
| `max_fractional_energy_loss`, `electron_cut_mev` | 0.25, 0.05 | Native transport limits |
| `compute_let` | false | Optional LET distribution, native units/method retained |
| `export_materials` | false | Native material and density maps |

Scoring grid resolution is configurable independently from the CT transport resolution. If resolution is supplied without origin or size, the first scoring voxel is aligned to the CT lower voxel edge and the number of full voxels is derived from CT bounds. This avoids scoring outside the transport volume; an incomplete boundary voxel is excluded. Use explicit spacing, size and LPS origin when matching a RayStation grid. If a statistical target is provided, MCsquare may run additional histories; a time or history cap can stop the run before the target is achieved.

The `input.overwrite_outside_roi` field is **null by default** (no cropping). Set it to an exact structure name and provide `input.rtstruct` to use OpenTPS's outside-ROI replacement. This replaces voxels outside the ROI with -1024 HU; it is not merely a display or dose-export mask. It can change dose physics; keep disabled unless intended. A separate scoring grid can restrict the scoring region without changing CT transport material.

Static PBS RayStation plans import beam energies, absolute spot MU (converted by OpenTPS from DICOM weights), isocenter, gantry and couch angles, and fractions. The wrapper checks MU and geometry. One binary range shifter per beam may be accepted only when the plan explicitly specifies the settings and an ID matches the BDL. No analog/multiple range shifters or other beam accessories are supported. This is a conservative research implementation, and supported inputs still require verification. Dynamic plans, multiple fraction groups, multiple paintings, nonaxial CT, enhanced CT and ambiguous reference frames are rejected.

## 4. Outputs and naming

Set `output_name="Dose_150MeV"` in the Python class,
`"output_name": "Dose_150MeV"` inside the JSON `output` object, or
`--output-name Dose_150MeV` on the CLI. These all produce:

| Export | Filename |
|---|---|
| NumPy dose | `Dose_150MeV.npy` |
| MetaImage header | `Dose_150MeV.mhd` |
| Companion voxel data | `Dose_150MeV.raw` |
| DICOM RT Dose (DICOM plan only, when enabled) | `Dose_150MeV.dcm` |
| LET (when enabled) | `Dose_150MeV_LET.npy/.mhd/.raw` |

Use `let_output_name` (or CLI `--let-output-name`) to specify a different
LET stem. Supply **ASCII filename stems without extensions or directories** (the MHD header is ASCII). Filenames
that collide with the native engine files or each other are rejected,
including case-insensitive collisions on Windows. Native MCsquare filenames
(`CT.mhd`, `config.txt`, `PlanPencil.txt`, etc.) stay fixed deliberately.
Always keep the matching MHD and RAW pair together.

The optional simulation `name` is independent of the filename and is recorded
in `run.json` (top-level `name` in JSON, `--name` on the CLI).
The completed manifest's `export_files` lists actual final exports,
and `result.files` gives their absolute paths. For example,
`result.files["dose_npy"]`; use `result.files.get("rt_dose")` if RT Dose
export may be disabled. Prepared runs list planned exports instead of
completed files. By default, older cases without custom names keep the
legacy filenames shown below.

```text
runs/dose_001/
  config.txt                    # native MCsquare configuration
  CT.mhd / CT.raw               # transport CT in native coordinates
  PlanPencil.txt                # native plan
  bdl.txt, Scanner/, Materials/ # staged engine files
  Outputs/                      # original MCsquare native files and progress
  dose_gy.npy                   # physical Gy, [z,y,x] NumPy array
  dose_gy.mhd / dose_gy.raw      # physical Gy, axial DICOM-LPS spatial convention
  RD_MCsquare.dcm               # optional research RT Dose referencing original RP
  let.npy, let.mhd / let.raw    # optional LET
  run.json                     # dose scope, grid, settings, reported progress
  case.json, inputs.json       # effective configuration and resolved paths
```

`Outputs/Dose.mhd` is native MCsquare dose, not the final absolute dose export. The returned `DoseImage` from OpenTPS has already applied protons-per-MU and planned-fraction scaling. This wrapper **does not normalize it a second time**. It only divides by the planned fraction count if `dose_scope` is `fraction`. Dose is physical Gy (no RBE correction). Use the final exported MHD, NumPy or DICOM dose for your separate analysis, not the raw engine dose. The RT Dose exporter preserves the source plan and frame references and writes a new research-only DICOM object. Import into myQA/RayStation has not been verified.

## 5. Manually specified beams

`examples/single_spot.case.json` and `examples/single_spot.plan.json` illustrate a 150 MeV, 1 MU spot. Set the energy within the selected BDL's commissioned energy range. Define other beams or layers using the same JSON schema. Each spot is `[x_mm, y_mm, MU]` in beam coordinates. `isocenter_lps_mm` is either `"ct_center"` or `[x,y,z]` in DICOM LPS mm. Manual cases can also use ordinary axial LPS MHD/RAW CT (set `ct_format` to `mhd`). They cannot export a linked RT Dose because no original DICOM plan exists; MHD/NumPy exports remain available.

## 6. Python API for future ridge-filter work

```python
from flashmc import run_case

result = run_case('examples/raystation.case.local.json', output_dir='runs/dose_002')
print(result.dose_gy.shape)  # z,y,x
print(result.dose.grid.spacing)  # x,y,z, mm
```

When you have an updated OpenTPS CT object (e.g., voxelized ridge-filter geometry) and the corresponding plan, BDL object and calibration object, you can avoid reading DICOM each time:

```python
from flashmc import DoseSettings, compute_objects

result = compute_objects(
    ct, plan, beam_model, calibration,
    output_dir='runs/filter_candidate_001',
    output_name='Filter_001_Dose',
    name='Filter candidate 001',
    settings=DoseSettings(primaries=2_000_000, scoring_spacing_mm=(2,2,2))
)
```

Here `ct`, `plan`, `beam_model` and `calibration` are already-loaded OpenTPS objects supplied by your research code. This lower-level API assumes the caller ensures the CT, plan and material geometry are physically consistent. It does not itself create a ridge filter, model the nozzle hardware, determine dose rate, or calculate FLASH coverage. Dose-rate work requires validated current/delivery timing and geometry/material transport.

## 7. Validation and GitHub

Run `python -m pytest -q`. Unit tests check settings, output axes and bounds, file export, fractional dose handling and wrapper behavior against a fake calculator. The DICOM export test needs pydicom. None of these tests prove physical accuracy. A first real engine test should use a matching homogeneous water CT and static single-energy PBS plan with a known BDL; inspect native config, MU, scoring grid, progress and absolute dose before relying on results. Confirm LET, range shifter and custom material support separately if using them. OpenTPS 3.0.1 is pinned because private configuration/isolation hooks are version-dependent. No live OpenTPS/MCsquare integration test was possible in the development environment (OpenTPS and pydicom are unavailable). The new class and output-naming tests use a fake calculator and mocked DICOM input/output; run them with `PYTHONPATH=src python -m unittest discover -s tests -p test_class_api.py -v` (on Windows PowerShell, set `$env:PYTHONPATH="src"` first). If the package has been installed, you do not need to set PYTHONPATH.

To publish the source after inspecting what is staged:

```powershell
git init
git add .
git status
git diff --cached --stat
git commit -m "Add headless MCsquare dose computation"
```

Create your repository on GitHub, then add its remote and push. Do not commit patient data, proprietary machine files, or actual simulation inputs/outputs. The included `.gitignore` excludes the recommended local folders and common binary formats, but review every staged file. No public license is assigned to your project without your choice; OpenTPS/MCsquare retain their upstream licenses.

## Upstream references

- OpenTPS final dose example: https://opentps.github.io/examples/auto_examples/DoseComputation/run_SimpleDoseCalculation.html
- OpenTPS core 3.0.1 package: https://pypi.org/project/opentps-core/3.0.1/
- Versioned MCsquare calculator source: https://gitlab.com/openmcsquare/opentps/-/blob/v3.0.1/opentps_core/opentps/core/processing/doseCalculation/protons/mcsquareDoseCalculator.py
- OpenTPS installation: https://opentps.org/quickstart/easy_quickstart.html
- MCsquare: https://openmcsquare.org/
