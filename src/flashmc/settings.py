"""Settings exposed by the headless dose-computation interface."""
from dataclasses import dataclass
import numpy as np
from .geometry import Grid


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def number(value, name, minimum=0, maximum=float('inf'), positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    if value < minimum or value > maximum or (positive and value <= 0):
        raise ValueError(f"{name} outside allowed range")
    return float(value)


def triplet(values, name, *, ints=False, positive=False):
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != 3:
        raise ValueError(f"{name} needs three xyz components")
    if ints:
        return tuple(integer(x, name, 1) for x in values)
    return tuple(number(x, name, 0 if positive else -float('inf'), positive=positive) for x in values)


@dataclass(frozen=True)
class DoseSettings:
    primaries: int = 10_000_000
    uncertainty_percent: float = 0.0  # zero: fixed history count; 2 means 2%, not .02
    scoring_spacing_mm: tuple | None = None
    scoring_size: tuple | None = None
    scoring_origin_mm: tuple | None = None  # LPS, center of first voxel
    threads: int = 0
    seed: int = 0
    max_primaries: int = 0
    max_simulation_minutes: int = 0
    dose_to_water: str = 'OnlineSPR'  # OpenTPS final dose default
    nuclear_interactions: bool = True
    secondary_protons: bool = True
    secondary_deuterons: bool = True
    secondary_alphas: bool = True
    energy_cut_mev: float = 0.5
    max_step_cm: float = 0.2
    max_fractional_energy_loss: float = 0.25
    electron_cut_mev: float = 0.05
    compute_let: bool = False
    export_materials: bool = False
    compute_uncertainty: bool = True
    dose_scope: str = 'course'

    def __post_init__(self):
        integer(self.primaries, 'primaries', 1000)
        for name in ('threads', 'seed', 'max_primaries', 'max_simulation_minutes'):
            integer(getattr(self, name), name)
        number(self.uncertainty_percent, 'uncertainty_percent', maximum=100)
        if self.uncertainty_percent and not self.compute_uncertainty:
            raise ValueError('Target uncertainty requires compute_uncertainty=True')
        if self.max_primaries and self.max_primaries < self.primaries:
            raise ValueError('max_primaries must be zero or >= primaries')
        for name in ('energy_cut_mev', 'max_step_cm', 'electron_cut_mev'):
            number(getattr(self, name), name, positive=True)
        number(self.max_fractional_energy_loss, 'max_fractional_energy_loss', maximum=1, positive=True)
        for name in ('compute_let', 'export_materials', 'compute_uncertainty', 'nuclear_interactions', 'secondary_protons', 'secondary_deuterons', 'secondary_alphas'):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f'{name} must be Boolean')
        if self.dose_to_water not in ('OnlineSPR', 'PostProcessing', 'Disabled'):
            raise ValueError('dose_to_water must be OnlineSPR, PostProcessing, or Disabled')
        if self.dose_scope not in ('course', 'fraction'):
            raise ValueError('dose_scope must be course or fraction')
        for name in ('scoring_spacing_mm', 'scoring_size', 'scoring_origin_mm'):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, triplet(value, name, ints=name == 'scoring_size', positive=name == 'scoring_spacing_mm'))

    def scoring_grid(self, ct: Grid):
        spacing = np.array(self.scoring_spacing_mm or ct.spacing, float)
        lo = np.array(ct.origin) - np.array(ct.spacing) / 2
        hi = lo + np.array(ct.size) * ct.spacing
        origin = np.array(self.scoring_origin_mm if self.scoring_origin_mm is not None else lo + spacing/2)
        # Keep the scoring volume within CT voxel boundaries. A fractional edge voxel is excluded.
        start = origin - spacing/2
        size = np.array(self.scoring_size or tuple(np.floor((hi - start)/spacing + 1e-8).astype(int)))
        if np.any(size < 1) or np.any(start < lo-1e-4) or np.any(start + size*spacing > hi+1e-4):
            raise ValueError('Scoring grid must fit within CT voxel bounds')
        return Grid(tuple(map(int, size)), tuple(spacing), tuple(origin))

    def native_options(self):
        return dict(Num_Threads=self.threads, RNG_Seed=self.seed,
                    Max_Num_Primaries=self.max_primaries, Max_Simulation_time=self.max_simulation_minutes,
                    Compute_stat_uncertainty=self.compute_uncertainty,
                    Dose_to_Water_conversion=self.dose_to_water,
                    Simulate_Nuclear_Interactions=self.nuclear_interactions,
                    Simulate_Secondary_Protons=self.secondary_protons,
                    Simulate_Secondary_Deuterons=self.secondary_deuterons,
                    Simulate_Secondary_Alphas=self.secondary_alphas,
                    E_Cut_Pro=self.energy_cut_mev, D_Max=self.max_step_cm,
                    Epsilon_Max=self.max_fractional_energy_loss, Te_Min=self.electron_cut_mev,
                    Densities_Output=self.export_materials, Materials_Output=self.export_materials)
