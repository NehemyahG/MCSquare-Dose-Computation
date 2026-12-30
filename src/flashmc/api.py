"""Simple, file-based Python interface for running MCsquare dose calculations."""
from dataclasses import asdict, replace
from pathlib import Path

from .settings import DoseSettings
from .outputs import ExportNames, validate_simulation_name
from .simulation import DoseResult, _run_config


class MCsquareSimulation:
    """Configure and execute MCsquare without opening the OpenTPS GUI.

    Required paths:
        ct_path: DICOM CT directory, or axial LPS MHD file in MHD mode.
        plan_path: DICOM RT Ion Plan, or JSON file in manual mode.
        bdl_path: Machine-specific BDL file (any filename).
        calibration_path: Scanner calibration directory or 'opentps_default'.
        output_dir: New directory for generated files; must not already exist.

    Optional settings:
        name: Descriptive simulation label written to run.json.
        output_name: Common filename stem for dose exports, WITHOUT extension.
            For example, 'Dose150' creates Dose150.npy/.mhd/.raw/.dcm.
            None keeps the original package's filenames.
        let_output_name: Separate LET filename stem (default: dose stem + '_LET').
        ct_format: 'dicom' (default) or 'mhd'.
        plan_format: 'dicom' (default) or 'manual'.
        ct_series_uid: Select one CT series when the folder contains several.
        rtstruct_path: Optional DICOM RT Structure Set.
        overwrite_outside_roi: Exact ROI name; None leaves CT unchanged.
        materials_path: Optional custom MCsquare material library directory.
        executable_path: Optional compatible MCsquare executable.
        export_rt_dose: None exports for DICOM plans in strict mode; False
            disables it. In synthetic-phantom exception mode the default is
            False; linked RT Dose cannot be exported if PatientID is inconsistent.
        allow_phantom_patient_id_mismatch: False by default. Only set True for
            a verified matching synthetic research phantom. FrameOfReferenceUID
            and StudyInstanceUID must still match; no DICOM inputs are modified.
        allow_bdl_scanning_magnets: False by default. Enable only for synthetic
            phantom research with a BDL commissioned for the exact PBS nozzle.
            Recognizes fixed MagnetX/MagnetY; no explicit magnetic field transport.
        settings: Optional existing DoseSettings object.

    Relative paths are anchored to the working directory at construction.
    Constructing or configuring this object does not run MCsquare or require
    installed OpenTPS. Actual input loading and validation happen at execution.
    """

    def __init__(self, *, ct_path, plan_path, bdl_path, calibration_path, output_dir,
                 name=None, output_name=None, let_output_name=None,
                 ct_format='dicom', plan_format='dicom', ct_series_uid=None,
                 rtstruct_path=None, overwrite_outside_roi=None, materials_path=None,
                 executable_path=None, export_rt_dose=None, settings=None,
                 allow_phantom_patient_id_mismatch=False, allow_bdl_scanning_magnets=False):
        self._base = Path.cwd().resolve()
        self.ct_path = ct_path
        self.plan_path = plan_path
        self.bdl_path = bdl_path
        self.calibration_path = calibration_path
        self.output_dir = output_dir
        self.name = validate_simulation_name(name)
        ExportNames.resolve(output_name, let_output_name)
        self.output_name = output_name
        self.let_output_name = let_output_name
        self.ct_format = ct_format
        self.plan_format = plan_format
        self.ct_series_uid = ct_series_uid
        self.rtstruct_path = rtstruct_path
        self.overwrite_outside_roi = overwrite_outside_roi
        self.materials_path = materials_path
        self.executable_path = executable_path
        self.export_rt_dose = export_rt_dose
        if not isinstance(allow_phantom_patient_id_mismatch, bool):
            raise ValueError('allow_phantom_patient_id_mismatch must be Boolean')
        self.allow_phantom_patient_id_mismatch = allow_phantom_patient_id_mismatch
        if not isinstance(allow_bdl_scanning_magnets, bool):
            raise ValueError('allow_bdl_scanning_magnets must be Boolean')
        self.allow_bdl_scanning_magnets = allow_bdl_scanning_magnets
        if settings is not None and not isinstance(settings, DoseSettings):
            raise TypeError('settings must be a DoseSettings object')
        self.settings = settings if settings is not None else DoseSettings()

    def configure(self, **parameters):
        """Change only the supplied Monte Carlo parameters and return self.

        Parameter names are the DoseSettings fields. Examples:
        configure(primaries=10_000_000, scoring_spacing_mm=(2, 2, 2))
        configure(uncertainty_percent=2.0, threads=8, compute_let=True)

        A value of 2.0 means 2% uncertainty (not 0.02). Values are validated
        immediately; settings from previous configure calls are retained.
        """
        self.settings = replace(self.settings, **parameters)
        return self

    def _path(self, path):
        # Convert paths to absolute strings for the common case-file loader.
        if path is None:
            return None
        return str((self._base / Path(path).expanduser()).resolve())

    def _case(self):
        """Build the same configuration used by the command-line JSON runner."""
        # Default to safe non-DICOM exports when the phantom exception is on.
        export = self.export_rt_dose
        if export is None:
            export = self.plan_format == 'dicom' and not self.allow_phantom_patient_id_mismatch
        return {
            'name': self.name,
            'input': {
                'ct': self._path(self.ct_path),
                'ct_format': self.ct_format,
                'ct_series_uid': self.ct_series_uid,
                'allow_phantom_patient_id_mismatch': self.allow_phantom_patient_id_mismatch,
                'allow_bdl_scanning_magnets': self.allow_bdl_scanning_magnets,
                'plan': self._path(self.plan_path),
                'plan_format': self.plan_format,
                'rtstruct': self._path(self.rtstruct_path),
                'overwrite_outside_roi': self.overwrite_outside_roi,
            },
            'beam_model': self._path(self.bdl_path),
            'scanner': ('opentps_default' if self.calibration_path == 'opentps_default'
                        else self._path(self.calibration_path)),
            'materials': self._path(self.materials_path),
            'engine_executable': self._path(self.executable_path),
            'simulation': asdict(self.settings),
            'output': {
                'directory': self._path(self.output_dir),
                'output_name': self.output_name,
                'let_output_name': self.let_output_name,
                'export_rt_dose': export,
            },
        }

    def compute_dose(self, *, output_dir=None, output_name=None, let_output_name=None,
                     name=None) -> DoseResult:
        """Run particle transport and return a DoseResult (physical Gy).

        result.dose_gy is the 3-D NumPy array indexed [z,y,x].
        result.dose.grid carries XYZ spacing, size and LPS origin in mm.
        result.files maps export keys to actual absolute file paths.
        Overrides apply to this run only. Use a new output_dir for every run.
        """
        return _run_config(self._case(), base=self._base,
                           output_dir=output_dir, output_name=output_name,
                           let_output_name=let_output_name, name=name)

    def prepare(self, *, output_dir=None, output_name=None, let_output_name=None,
                name=None) -> Path:
        """Generate native inputs without particle transport; returns the folder.

        Use a different output directory when subsequently calling compute_dose.
        """
        return _run_config(self._case(), base=self._base,
                           output_dir=output_dir, output_name=output_name,
                           let_output_name=let_output_name, name=name, prepare_only=True)
