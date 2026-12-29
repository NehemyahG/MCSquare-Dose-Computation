"""Mocked process-launch tests; actual Windows/UNC transport requires a host test."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flashmc.backend import make_calculator, _relativize_native_config
from flashmc.settings import DoseSettings
from test_class_api import FakeCalculator


def prepare_native_files(root):
    """Stand-in for OpenTPS's actual config and input-file serialization."""
    paths = {
        'CT_File': 'CT.mhd',
        'HU_Density_Conversion_File': 'Scanner/HU_Density_Conversion.txt',
        'HU_Material_Conversion_File': 'Scanner/HU_Material_Conversion.txt',
        'BDL_Machine_Parameter_File': 'bdl.txt',
        'BDL_Plan_File': 'PlanPencil.txt',
    }
    lines = ['# MCsquare input example\r\n', 'Num_Primaries 123456 # untouched\r\n']
    for key, relative in paths.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('prepared data')
        lines.append(f'{key:<32} {target}   # native path\r\n')
    lines.append('Output_Directory Outputs # relative already\r\n')
    lines.append('Optimization_Mode False # untouched\r\n')
    (root/'config.txt').write_bytes(''.join(lines).encode('utf-8'))
    (root/'Materials').mkdir()
    return paths


class TestWindowsLauncher(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='Run with spaces ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.exe = self.root / 'MCsquare_win.exe'
        self.exe.touch()
        self.paths = prepare_native_files(self.root)
        self.calc = make_calculator(FakeCalculator, self.root, DoseSettings())

    @patch('flashmc.backend.sys.platform', 'win32')
    @patch('flashmc.backend.subprocess.run')
    def test_bundled_engine_bypasses_cmd(self, run):
        self.calc._startMCsquare()
        run.assert_called_once()
        args, kwargs = run.call_args
        self.assertEqual(args[0], [str(self.exe)])
        self.assertEqual(kwargs['executable'], str(self.exe))
        self.assertEqual(kwargs['cwd'], str(self.root))
        self.assertEqual(kwargs['env']['MCsquare_Materials_Dir'],
                         'Materials')
        self.assertFalse(kwargs['shell'])
        self.assertTrue(kwargs['check'])
        self.assertEqual(kwargs['stderr'], subprocess.STDOUT)
        self.assertTrue((self.root / 'engine.log').is_file())
        content = (self.root / 'config.txt').read_text()
        for key, relative in self.paths.items():
            self.assertIn(f'{key:<32} {relative}   # native path', content)
        self.assertIn('Num_Primaries 123456 # untouched', content)
        self.assertIn('Output_Directory Outputs # relative already', content)
        self.assertIn('Optimization_Mode False # untouched', content)

    @patch('flashmc.backend.sys.platform', 'win32')
    @patch('flashmc.backend.subprocess.run')
    def test_nonzero_exit_fails_before_dose_import(self, run):
        run.side_effect = subprocess.CalledProcessError(2, [str(self.exe)])
        with self.assertRaisesRegex(RuntimeError, 'code 2.*engine.log'):
            self.calc._startMCsquare()

    @patch('flashmc.backend.sys.platform', 'win32')
    @patch('flashmc.backend.subprocess.run')
    def test_missing_binary_is_reported(self, run):
        self.exe.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'executable not found'):
            self.calc._startMCsquare()
        run.assert_not_called()

    @patch('flashmc.backend.sys.platform', 'linux')
    @patch.object(FakeCalculator, '_startMCsquare')
    @patch('flashmc.backend.subprocess.run')
    def test_default_linux_keeps_upstream_launcher(self, run, parent):
        self.calc._startMCsquare()
        parent.assert_called_once_with(opti=False)
        run.assert_not_called()

    @patch('flashmc.backend.subprocess.run')
    def test_custom_executable_keeps_config_argument(self, run):
        external = self.root / 'custom executable'
        external.touch()
        other = self.root / 'another run'
        other.mkdir()
        prepare_native_files(other)
        calc = make_calculator(FakeCalculator, other, DoseSettings(), external)
        calc._startMCsquare()
        args, kwargs = run.call_args
        self.assertEqual(args[0], [str(external), 'config.txt'])
        self.assertEqual(kwargs['env']['MCsquare_Materials_Dir'], 'Materials')


    def test_rewrite_preserves_nonpath_settings_and_is_idempotent(self):
        config = self.root/'config.txt'
        _relativize_native_config(config, self.root)
        after = config.read_bytes()
        self.assertIn(b'Num_Primaries 123456 # untouched\r\n', after)
        self.assertIn(b'Optimization_Mode False # untouched\r\n', after)
        self.assertNotIn(str(self.root).encode(), after)
        _relativize_native_config(config, self.root)
        self.assertEqual(config.read_bytes(), after)
        for relative in self.paths.values():
            self.assertEqual((self.root/relative).read_text(), 'prepared data')

    @patch('flashmc.backend.sys.platform', 'win32')
    @patch('flashmc.backend.subprocess.run')
    def test_outside_input_rejected_without_changing_config(self, run):
        config = self.root/'config.txt'
        content = config.read_text().replace(str(self.root/'CT.mhd'), str(self.root.parent/'wrong.mhd'))
        config.write_text(content)
        before = config.read_bytes()
        with self.assertRaisesRegex(ValueError, 'inside the run folder'):
            self.calc._startMCsquare()
        self.assertEqual(config.read_bytes(), before)
        run.assert_not_called()

    @patch('flashmc.backend.sys.platform', 'win32')
    @patch('flashmc.backend.subprocess.run')
    def test_missing_native_input_rejected(self, run):
        (self.root/'PlanPencil.txt').unlink()
        before = (self.root/'config.txt').read_bytes()
        with self.assertRaisesRegex(FileNotFoundError, 'BDL_Plan_File'):
            self.calc._startMCsquare()
        self.assertEqual((self.root/'config.txt').read_bytes(), before)
        run.assert_not_called()

    def test_duplicate_and_missing_keys_rejected(self):
        config = self.root/'config.txt'
        before = config.read_bytes()
        config.write_bytes(before + b'CT_File CT.mhd\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate or empty'):
            _relativize_native_config(config, self.root)
        config.write_bytes(b'CT_File CT.mhd\n')
        with self.assertRaisesRegex(ValueError, 'lacks path fields'):
            _relativize_native_config(config, self.root)

    def test_space_in_relative_path_rejected(self):
        config = self.root/'config.txt'
        (self.root/'bad CT.mhd').touch()
        config.write_text(config.read_text().replace(str(self.root/'CT.mhd'), str(self.root/'bad CT.mhd')))
        with self.assertRaisesRegex(ValueError, 'whitespace-free path'):
            _relativize_native_config(config, self.root)


if __name__ == '__main__':
    unittest.main()
