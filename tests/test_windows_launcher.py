"""Mocked process-launch tests; actual Windows/UNC transport requires a host test."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flashmc.backend import make_calculator
from flashmc.settings import DoseSettings
from test_class_api import FakeCalculator


class TestWindowsLauncher(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='Run with spaces ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.exe = self.root / 'MCsquare_win.exe'
        self.exe.touch()
        (self.root / 'config.txt').touch()
        (self.root / 'Materials').mkdir()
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
                         str(self.root / 'Materials'))
        self.assertFalse(kwargs['shell'])
        self.assertTrue(kwargs['check'])
        self.assertEqual(kwargs['stderr'], subprocess.STDOUT)
        self.assertTrue((self.root / 'engine.log').is_file())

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
        (other/'config.txt').touch()
        (other/'Materials').mkdir()
        calc = make_calculator(FakeCalculator, other, DoseSettings(), external)
        calc._startMCsquare()
        args, kwargs = run.call_args
        self.assertEqual(args[0], [str(external), 'config.txt'])
        self.assertEqual(kwargs['env']['MCsquare_Materials_Dir'], str(other / 'Materials'))


if __name__ == '__main__':
    unittest.main()
