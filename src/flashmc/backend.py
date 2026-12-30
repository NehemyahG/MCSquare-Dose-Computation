"""Thin headless adapter to OpenTPS's final-dose MCsquare calculator.

All beam transport and absolute dose normalization are delegated to OpenTPS.
Private hooks below are intentionally confined to this file and target 3.0.1.
"""
from pathlib import Path
import logging
import os
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from .geometry import Grid, Volume

logger = logging.getLogger(__name__)


def load_engine():
    try:
        installed = version('opentps-core')
    except PackageNotFoundError as e:
        raise RuntimeError('Install opentps-core==3.0.1 in Python 3.12 (see README).') from e
    if installed != '3.0.1':
        raise RuntimeError(f'This adapter targets opentps-core 3.0.1; found {installed}. Use the documented environment.')
    from opentps.core.io import dicomIO, mcsquareIO
    from opentps.core.io.scannerReader import readScanner
    from opentps.core.processing.doseCalculation.protons.mcsquareDoseCalculator import MCsquareDoseCalculator
    return MCsquareDoseCalculator, dicomIO, mcsquareIO, readScanner


# MCsquare's text configuration parser treats whitespace as a separator.
# Only these known path fields may be rewritten; beam and scoring settings
# are never edited. OpenTPS writes the corresponding files in the run folder.
_NATIVE_PATH_KEYS = frozenset({
    'CT_File', 'HU_Density_Conversion_File', 'HU_Material_Conversion_File',
    'BDL_Machine_Parameter_File', 'BDL_Plan_File', 'Output_Directory',
})


def _relativize_native_config(config, root):
    """Use unambiguous relative paths to exactly the same prepared files."""
    root = Path(root).resolve()
    config = Path(config)
    with config.open('r', encoding='utf-8', newline='') as stream:
        original = stream.read()
    lines = []
    seen = set()
    for line in original.splitlines(keepends=True):
        # Preserve comments and all non-path settings verbatim.
        body = line.rstrip('\r\n')
        ending = line[len(body):]
        head, sep, comment = body.partition('#')
        parts = head.split(maxsplit=1)
        if not parts or parts[0] not in _NATIVE_PATH_KEYS:
            lines.append(line)
            continue
        key = parts[0]
        if key in seen or len(parts) != 2:
            raise ValueError(f'Duplicate or empty MCsquare path field: {key}')
        seen.add(key)
        value = parts[1].strip()
        raw = value[1:-1] if value.startswith('"') and value.endswith('"') else value
        if not raw:
            raise ValueError(f'Empty MCsquare path field: {key}')
        target = (root / Path(raw)).resolve()
        try:
            relative = target.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError(f'MCsquare {key} must refer to a file or directory inside the run folder') from exc
        if relative == '.' or any(c.isspace() or c == '#' for c in relative):
            raise ValueError(f'MCsquare {key} needs a whitespace-free path within the run folder')
        if key == 'Output_Directory':
            # The engine may create this directory when it runs.
            if target.exists() and not target.is_dir():
                raise ValueError(f'MCsquare output path is not a directory: {target}')
        elif not target.is_file():
            raise FileNotFoundError(f'MCsquare input {key} not found: {target}')
        # Replace just the value, preserving spacing, comments and line endings.
        start = head.index(value, head.index(key) + len(key))
        lines.append(head[:start] + relative + head[start + len(value):] + sep + comment + ending)
    missing = _NATIVE_PATH_KEYS - seen
    if missing:
        raise ValueError(f'MCsquare configuration lacks path fields: {", ".join(sorted(missing))}')
    updated = ''.join(lines)
    if updated != original:
        # Validate all fields before changing anything, then replace atomically.
        tmp = config.with_name(config.name + '.relative.tmp')
        with tmp.open('w', encoding='utf-8', newline='') as stream:
            stream.write(updated)
        tmp.replace(config)
        logger.info('Using relative MCsquare input and output paths in %s', config)


def make_calculator(base, run_dir, settings, executable=None):
    """Isolate native inputs/outputs and expose additional native settings."""
    root = Path(run_dir).resolve()
    for attr in ('_mcsquareSimuDir', '_doseComputationConfig', '_startMCsquare', 'computeDose', 'setScoringParameters'):
        if not hasattr(base, attr):
            raise RuntimeError(f'Unsupported OpenTPS calculator API: {attr}')

    class ResearchCalculator(base):
        @property
        def _mcsquareSimuDir(self):
            # Upstream initializes output filenames in its constructor.
            # Override before that happens so every run gets independent paths.
            return str(root)

        @property
        def _doseComputationConfig(self):
            cfg = super()._doseComputationConfig
            for key, value in settings.native_options().items():
                if key not in cfg.config:
                    raise RuntimeError(f'Installed MCsquare configuration lacks {key}')
                cfg[key] = value
            return cfg

        def _startMCsquare(self, opti=False):
            if opti:
                raise ValueError('Optimization is outside this package scope')
            # On Windows the upstream batch launcher runs through CMD, which
            # rejects UNC working directories and can split paths with spaces.
            # Start the same bundled executable directly after OpenTPS has
            # prepared its normal native inputs. No drive remapping or copying
            # simulation data to local storage is needed.
            if executable is None and sys.platform != 'win32':
                return super()._startMCsquare(opti=opti)
            program = (root / 'MCsquare_win.exe' if executable is None
                       else Path(executable).resolve())
            config = root / 'config.txt'
            materials = root / 'Materials'
            if not program.is_file():
                raise FileNotFoundError(f'MCsquare executable not found: {program}')
            if not config.is_file():
                raise FileNotFoundError(f'MCsquare configuration not found: {config}')
            if not materials.is_dir():
                raise FileNotFoundError(f'MCsquare materials directory not found: {materials}')
            # The native parser cannot read absolute paths with embedded spaces.
            # Keep its path references inside this run, without moving any file.
            _relativize_native_config(config, root)
            # The child starts in root: the relative Materials directory is
            # exactly the same one that OpenTPS has prepared.
            env = os.environ.copy()
            env['MCsquare_Materials_Dir'] = materials.name
            # The bundled Windows engine uses config.txt in its working
            # directory by default. Preserve the explicit configuration
            # argument previously used for a custom compatible executable.
            args = [str(program)] if executable is None else [str(program), config.name]
            log_path = root / 'engine.log'
            logger.info('Starting MCsquare directly; native output: %s', log_path)
            with log_path.open('w', encoding='utf-8') as log:
                try:
                    subprocess.run(args, executable=str(program), cwd=str(root),
                                   env=env, shell=False, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(
                        f'MCsquare exited with code {exc.returncode}; see {log_path}'
                    ) from exc

    calc = ResearchCalculator()
    calc.nbPrimaries = settings.primaries
    calc.statUncertainty = settings.uncertainty_percent
    return calc


def image_grid(image):
    return Grid(tuple(map(int, image.gridSize)), tuple(map(float, image.spacing)), tuple(map(float, image.origin)))


def dose_volume(image, expected_grid, frame_uid, divisor=1):
    # OpenTPS array order is xyz; file/export convention here is zyx.
    grid = image_grid(image)
    if not grid.same_as(expected_grid, atol=1e-3):
        raise ValueError(f'Returned grid {grid} does not match requested grid {expected_grid}')
    data = np.asarray(image.imageArray, dtype=np.float64).transpose(2,1,0) / divisor
    vol = Volume(data, grid, frame_uid)
    if np.any(data < 0) or float(data.max()) <= 0:
        raise ValueError('Dose is negative or entirely zero; check geometry and engine logs')
    return vol


def check_plan_model(plan, bdl, grid):
    """Prevent silent out-of-BDL energies, invalid weights and geometry."""
    energies = np.asarray(bdl.nominalEnergy, float)
    if energies.ndim != 1 or len(energies)<2 or not np.isfinite(energies).all():
        raise ValueError('Invalid BDL nominal energy table')
    if int(plan.numberOfFractionsPlanned)<1 or not len(plan):
        raise ValueError('Invalid plan fractions or empty plan')
    delivered = 0.
    for beam in plan:
        grid.native_isocenter(beam.isocenterPosition)
        if not np.isfinite([beam.gantryAngle,beam.couchAngle]).all() or not len(beam):
            raise ValueError('Invalid beam angle or empty beam')
        for layer in beam:
            e=float(layer.nominalEnergy)
            if not np.isfinite(e) or e<energies.min()-1e-6 or e>energies.max()+1e-6:
                raise ValueError(f'Energy {e} MeV is outside the BDL nominal energy range')
            mu=np.asarray(layer.spotMUs,float).reshape(-1)
            xy=np.asarray(layer.spotXY,float)
            if not len(mu) or xy.shape!=(len(mu),2) or not np.isfinite(xy).all() or not np.isfinite(mu).all() or np.any(mu<0) or mu.sum()<=0:
                raise ValueError('Invalid spot positions or MU')
            calibration=float(bdl.computeMU2Protons(e))
            if not np.isfinite(calibration) or calibration<=0:
                raise ValueError('Invalid protons/MU calibration')
            delivered+=float(mu.sum())*calibration
    if not np.isfinite(delivered) or delivered<=0:
        raise ValueError('Invalid delivered proton total')
    return delivered
