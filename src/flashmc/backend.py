"""Thin headless adapter to OpenTPS's final-dose MCsquare calculator.

All beam transport and absolute dose normalization are delegated to OpenTPS.
Private hooks below are intentionally confined to this file and target 3.0.1.
"""
from pathlib import Path
import subprocess
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from .geometry import Grid, Volume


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
            # Default uses the platform-specific runner bundled with OpenTPS.
            # For a user-supplied executable use the native config file directly.
            if executable is None:
                return super()._startMCsquare(opti=opti)
            if opti:
                raise ValueError('Optimization is outside this package scope')
            with (root/'engine.log').open('w', encoding='utf-8') as log:
                subprocess.run([str(executable), 'config.txt'], cwd=root, stdout=log,
                               stderr=subprocess.STDOUT, check=True)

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
