"""Naming of final research exports (not the native MCsquare input files)."""
from dataclasses import dataclass
import re


# MCsquare expects its own filenames. Never let a custom dose name
# overwrite the input CT or confuse native files with physical dose exports.
_RESERVED = {
    'ct', 'config', 'planpencil', 'bdl', 'scanner', 'materials', 'outputs',
    'run', 'case', 'inputs', 'engine', 'hu_density_conversion',
    'hu_material_conversion',
}
_WINDOWS_DEVICE = re.compile(r'^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])$', re.I)


def validate_stem(value, field):
    """Accept a portable filename stem, not a path or an output extension."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f'{field} must be a nonempty filename stem')
    if (value in ('.', '..') or value.endswith('.') or
            re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', value)):
        raise ValueError(f'{field} cannot contain path separators or invalid filename characters')
    if not value.isascii():
        raise ValueError(f'{field} must use ASCII characters for MHD compatibility')
    if value.lower().endswith(('.dcm', '.mhd', '.raw', '.npy')):
        raise ValueError(f'{field} must omit the file extension')
    if value.casefold() in _RESERVED or _WINDOWS_DEVICE.fullmatch(value.split('.')[0]):
        raise ValueError(f'{field} conflicts with a reserved filename: {value!r}')
    return value


def validate_simulation_name(name):
    """A descriptive metadata label; it is never used as a filesystem path."""
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError('name must be a nonempty string or None')
    return name


@dataclass(frozen=True)
class ExportNames:
    dose: str
    rt_dose: str
    let: str

    @classmethod
    def resolve(cls, output_name=None, let_output_name=None):
        # Keep previous filenames when no custom name is provided.
        if output_name is None:
            dose, rt_dose, default_let = 'dose_gy', 'RD_MCsquare', 'let'
        else:
            dose = rt_dose = validate_stem(output_name, 'output_name')
            default_let = dose + '_LET'
        let = validate_stem(let_output_name if let_output_name is not None else default_let,
                            'let_output_name')
        if let.casefold() == dose.casefold():
            raise ValueError('LET and dose output names must differ')
        return cls(dose, rt_dose, let)

    def files(self, *, export_rt_dose, compute_let):
        """Relative filenames for the enabled final outputs."""
        result = {
            'dose_npy': self.dose + '.npy',
            'dose_mhd': self.dose + '.mhd',
            'dose_raw': self.dose + '.raw',
        }
        if export_rt_dose:
            result['rt_dose'] = self.rt_dose + '.dcm'
        if compute_let:
            result.update(let_npy=self.let + '.npy', let_mhd=self.let + '.mhd',
                          let_raw=self.let + '.raw')
        return result
