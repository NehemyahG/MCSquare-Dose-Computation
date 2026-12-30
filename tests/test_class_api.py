"""Regression tests for the public class, CLI/JSON and custom output names.

These tests use a fake dose engine and mock DICOM readers/writer. They exercise
the real path/configuration code, NumPy export, MHD/RAW export and manifests,
but do not test transport or DICOM encoding. Only NumPy is required.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from flashmc import MCsquareSimulation, DoseSettings, compute_objects, run_case
from flashmc.backend import image_grid
from flashmc.geometry import Grid, read_mhd
from flashmc.outputs import ExportNames
from flashmc.cli import main


class FakeConfig(dict):
    @property
    def config(self):
        return self


class FakeCalculator:
    """Minimal stand-in for the OpenTPS API used by the wrapper."""
    @property
    def _mcsquareSimuDir(self):
        raise NotImplementedError

    @property
    def _doseComputationConfig(self):
        return FakeConfig(DoseSettings().native_options())

    def _startMCsquare(self, opti=False):
        pass

    def __init__(self):
        self.root = Path(self._mcsquareSimuDir)
        (self.root / 'Outputs').mkdir()

    def setScoringParameters(self, scoringGridSize, scoringSpacing, scoringOrigin):
        self.grid = Grid(tuple(scoringGridSize), tuple(scoringSpacing), tuple(scoringOrigin))

    def _writeFilesToSimuDir(self):
        (self.root / 'config.txt').write_text(json.dumps(self._config))
        # A sentinel lets tests check a native CT would not be overwritten.
        (self.root / 'CT.mhd').write_text('native CT')

    def computeDose(self, ct, plan):
        self._config = self._doseComputationConfig
        self._writeFilesToSimuDir()
        a = np.arange(1, np.prod(self.grid.size) + 1).reshape(self.grid.size)
        return SimpleNamespace(gridSize=self.grid.size, spacing=self.grid.spacing,
                               origin=self.grid.origin, imageArray=a * plan.numberOfFractionsPlanned)

    def computeDoseAndLET(self, ct, plan):
        dose = self.computeDose(ct, plan)
        let = SimpleNamespace(gridSize=self.grid.size, spacing=self.grid.spacing,
                              origin=self.grid.origin, imageArray=np.full(self.grid.size, 7.0))
        return dose, let

    def getSimulationProgress(self):
        return 10000, 1.3


class Beam(list):
    isocenterPosition = (2, 2, 2)
    gantryAngle = couchAngle = 0.0


class Plan(list):
    numberOfFractionsPlanned = 3


class TestClassAPI(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Deliberately use uncommon filenames and directory names.
        self.ct_path = self.root / 'water phantom custom'
        self.ct_path.mkdir()
        self.plan_path = self.root / 'Beam 150 MeV.dcm'
        self.plan_path.touch()
        self.bdl_path = self.root / 'Custom Machine Model.txt'
        self.bdl_path.touch()
        self.calibration = self.root / 'my calibration'
        self.calibration.mkdir()
        self.ct = SimpleNamespace(gridSize=(4, 5, 6), spacing=(2., 2., 2.),
                                  origin=(0., 0., 0.), imageArray=np.zeros((4, 5, 6)),
                                  frameOfReferenceUID='1.2.3', patient=object())
        layer = SimpleNamespace(nominalEnergy=150., spotXY=np.array([[0., 0.]]),
                                spotMUs=np.array([2.]))
        self.plan = Plan([Beam([layer])])
        self.bdl = SimpleNamespace(nominalEnergy=np.array([100., 200.]),
                                   computeMU2Protons=lambda e: 1e8)
        self.source = SimpleNamespace(FrameOfReferenceUID='1.2.3', StudyInstanceUID='1.2.8', PatientID='SYNTHETIC',
                         FractionGroupSequence=[SimpleNamespace(FractionGroupNumber=1, NumberOfFractionsPlanned=3)])
        self.header = SimpleNamespace(SeriesInstanceUID='1.2.4', FrameOfReferenceUID='1.2.3', StudyInstanceUID='1.2.8', PatientID='SYNTHETIC')
        self.dicom = SimpleNamespace(readDicomCT=Mock(return_value=self.ct),
                                     readDicomPlan=Mock(return_value=self.plan))
        self.mc_io = SimpleNamespace(readBDL=Mock(return_value=self.bdl))
        self.read_scanner = Mock(return_value=object())

        def fake_dicom_export(path, *args):
            Path(path).write_bytes(b'MOCK ONLY - not actual DICOM')

        from flashmc.inputs import validate_plan_identity
        def fake_plan_header(path, header, *, allow_phantom_patient_id_mismatch=False,
                             allow_bdl_scanning_magnets=False):
            validate_plan_identity(self.source, header,
                allow_phantom_patient_id_mismatch=allow_phantom_patient_id_mismatch)
            return self.source, [], {}

        patches = {
            'load_engine': Mock(return_value=(FakeCalculator, self.dicom, self.mc_io, self.read_scanner)),
            'ct_headers': Mock(return_value=(['custom CT filename.dcm'], self.header, image_grid(self.ct))),
            'plan_header': Mock(side_effect=fake_plan_header),
            'match_imported_plan': Mock(),
            'write_research_rt_dose': Mock(side_effect=fake_dicom_export),
            'version': Mock(return_value='3.0.1'),
        }
        for attr, replacement in patches.items():
            patcher = patch('flashmc.simulation.' + attr, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.sim = MCsquareSimulation(name='Test A', ct_path=self.ct_path,
                     plan_path=self.plan_path, bdl_path=self.bdl_path,
                     calibration_path=self.calibration, output_dir=self.root / 'run A',
                     output_name='Dose 150 MeV.v1')

    def test_custom_dose_and_let_exports(self):
        self.assertIs(self.sim.configure(primaries=10_000, compute_let=True), self.sim)
        self.sim.configure(threads=4, dose_scope='fraction', uncertainty_percent=2.0)
        result = self.sim.compute_dose()
        self.assertEqual(result.dose_gy.shape, (6, 5, 4))
        self.assertEqual(result.dose_gy[0, 0, 1], 31)
        self.assertEqual(result.files['rt_dose'].name, 'Dose 150 MeV.v1.dcm')
        self.assertEqual(result.files['let_npy'].name, 'Dose 150 MeV.v1_LET.npy')
        self.assertEqual(len(result.files), 7)
        self.assertTrue(all(p.is_file() for p in result.files.values()))
        self.assertEqual(result.files['dose_raw'].name, 'Dose 150 MeV.v1.raw')
        self.assertIn('ElementDataFile = Dose 150 MeV.v1.raw', result.files['dose_mhd'].read_text())
        np.testing.assert_allclose(np.load(result.files['dose_npy']), result.dose_gy)
        np.testing.assert_allclose(read_mhd(result.files['dose_mhd']).data, result.dose_gy)
        np.testing.assert_allclose(read_mhd(result.files['let_mhd']).data, 7.)
        self.assertEqual((result.output_dir/'CT.mhd').read_text(), 'native CT')
        manifest = json.loads((result.output_dir/'run.json').read_text())
        self.assertEqual(manifest['name'], 'Test A')
        self.assertEqual(manifest['export_files']['dose_npy'], result.files['dose_npy'].name)
        self.assertEqual(manifest['settings']['primaries'], 10_000)
        self.assertEqual(manifest['settings']['threads'], 4)
        self.assertTrue(manifest['uncertainty_target_met'])
        saved = json.loads((result.output_dir/'case.json').read_text())
        self.assertEqual(saved['input']['ct'], str(self.ct_path))
        self.assertEqual(saved['output']['output_name'], 'Dose 150 MeV.v1')
        self.dicom.readDicomPlan.assert_called_with(str(self.plan_path))
        self.mc_io.readBDL.assert_called_with(str(self.bdl_path), materialsPath='default')

    def test_run_overrides_do_not_mutate_defaults(self):
        result = self.sim.compute_dose(output_dir=self.root/'run B', output_name='Another',
                                       name='Test B', let_output_name='SeparateLET')
        self.assertEqual(result.files['dose_npy'].name, 'Another.npy')
        self.assertNotIn('let_npy', result.files)
        self.assertEqual(self.sim.output_name, 'Dose 150 MeV.v1')
        self.assertEqual(self.sim.name, 'Test A')
        self.assertFalse(Path(self.sim.output_dir).exists())

    def test_prepare_no_final_exports(self):
        target = self.root/'prepared'
        prepared = self.sim.prepare(output_dir=target)
        self.assertEqual(prepared, target)
        self.assertTrue((target/'config.txt').exists())
        manifest = json.loads((target/'run.json').read_text())
        self.assertEqual(manifest['status'], 'prepared')
        self.assertNotIn('export_files', manifest)
        self.assertFalse((target/'Dose 150 MeV.v1.npy').exists())

    def test_collision_and_existing_folder_rejected(self):
        self.sim.compute_dose()
        with self.assertRaises(FileExistsError):
            self.sim.compute_dose()
        with self.assertRaises(ValueError):
            self.sim.compute_dose(output_dir=self.root/'unsafe', output_name='ct')
        self.assertFalse((self.root/'unsafe').exists())

    def test_opt_out_of_rt_dose_and_separate_let_name(self):
        self.sim.export_rt_dose = False
        self.sim.let_output_name = 'Custom_LET'
        result = self.sim.configure(compute_let=True).compute_dose()
        self.assertNotIn('rt_dose', result.files)
        self.assertEqual(result.files['let_mhd'].name, 'Custom_LET.mhd')

    def test_json_legacy_and_cli_override(self):
        cfg = self.sim._case()
        cfg['output'].pop('output_name')
        cfg['output'].pop('let_output_name')
        cfg['output']['directory'] = 'legacy'
        case = self.root/'case.json'
        case.write_text(json.dumps(cfg))
        result = run_case(case)
        self.assertEqual(result.files['dose_npy'].name, 'dose_gy.npy')
        self.assertEqual(result.files['rt_dose'].name, 'RD_MCsquare.dcm')
        cli_dir = self.root/'cli'
        code = main(['run', str(case), '--output-dir', str(cli_dir),
                     '--output-name', 'CLI_Dose', '--name', 'CLI test'])
        self.assertEqual(code, 0)
        self.assertTrue((cli_dir/'CLI_Dose.dcm').exists())
        self.assertEqual(json.loads((cli_dir/'run.json').read_text())['name'], 'CLI test')

    def test_json_output_name_and_low_level_interface(self):
        cfg = self.sim._case()
        case = self.root/'named.json'
        case.write_text(json.dumps(cfg))
        result = run_case(case)
        self.assertEqual(result.files['dose_npy'].name, 'Dose 150 MeV.v1.npy')
        direct = compute_objects(self.ct, self.plan, self.bdl, object(),
                     output_dir=self.root/'direct', calculator_base=FakeCalculator,
                     output_name='Direct', settings=DoseSettings(compute_let=True))
        self.assertEqual(direct.files['dose_npy'].name, 'Direct.npy')
        self.assertEqual(direct.files['let_npy'].name, 'Direct_LET.npy')

    def test_manual_plan_defaults_to_no_rt_dose(self):
        self.sim.plan_format = 'manual'
        self.sim.plan_path = self.root / 'manual beams.json'
        self.sim.plan_path.write_text('{}')
        with patch('flashmc.simulation.manual_plan', return_value=self.plan) as loader:
            result = self.sim.compute_dose()
        loader.assert_called_once_with(self.sim.plan_path, self.ct)
        self.assertNotIn('rt_dose', result.files)
        self.assertTrue(result.files['dose_mhd'].is_file())

    def test_mismatched_patient_id_rejected_by_default(self):
        self.source.PatientID = 'SYNTHETIC_OTHER'
        with self.assertRaisesRegex(ValueError, 'PatientID=mismatch'):
            self.sim.compute_dose()
        self.assertFalse(Path(self.sim.output_dir).exists())

    def test_explicit_phantom_exception_records_diagnostics(self):
        self.source.PatientID = 'SYNTHETIC_OTHER'
        self.sim.allow_phantom_patient_id_mismatch = True
        with self.assertLogs('flashmc.inputs', level='WARNING'):
            result = self.sim.compute_dose()
        self.assertNotIn('rt_dose', result.files)
        self.assertTrue(result.files['dose_mhd'].is_file())
        manifest = json.loads((result.output_dir/'run.json').read_text())
        identity = manifest['dicom_identity_validation']
        self.assertTrue(identity['allow_phantom_patient_id_mismatch'])
        self.assertEqual(identity['status']['PatientID'], 'mismatch')
        self.assertEqual(identity['status']['FrameOfReferenceUID'], 'match')
        self.assertEqual(identity['status']['StudyInstanceUID'], 'match')
        self.assertNotIn('SYNTHETIC_OTHER', json.dumps(identity))
        case = json.loads((result.output_dir/'case.json').read_text())
        self.assertTrue(case['input']['allow_phantom_patient_id_mismatch'])
        self.assertFalse(case['output']['export_rt_dose'])

    def test_phantom_exception_cannot_override_frame_or_study_mismatch(self):
        self.sim.allow_phantom_patient_id_mismatch = True
        for field in ('FrameOfReferenceUID', 'StudyInstanceUID'):
            original = getattr(self.source, field)
            try:
                setattr(self.source, field, '1.2.999')
                with self.assertRaisesRegex(ValueError, 'frame/study validation failed'):
                    self.sim.compute_dose()
            finally:
                setattr(self.source, field, original)
        self.assertFalse(Path(self.sim.output_dir).exists())

    def test_phantom_exception_rejects_linked_rt_dose_on_mismatch(self):
        self.sim.allow_phantom_patient_id_mismatch = True
        self.sim.export_rt_dose = True
        self.source.PatientID = 'SYNTHETIC_OTHER'
        with self.assertLogs('flashmc.inputs', level='WARNING'):
            with self.assertRaisesRegex(ValueError, 'Linked RT Dose export blocked'):
                self.sim.compute_dose()
        self.assertFalse(Path(self.sim.output_dir).exists())

    def test_phantom_exception_json_and_prepare(self):
        self.sim.allow_phantom_patient_id_mismatch = True
        self.source.PatientID = ''
        cfg = self.sim._case()
        case = self.root/'phantom.json'
        case.write_text(json.dumps(cfg))
        with self.assertLogs('flashmc.inputs', level='WARNING'):
            prepared = run_case(case, prepare_only=True)
        manifest = json.loads((prepared/'run.json').read_text())
        self.assertEqual(manifest['status'], 'prepared')
        self.assertEqual(manifest['dicom_identity_validation']['status']['PatientID'],
                         'missing in RT Ion Plan')

    def test_phantom_exception_requires_boolean(self):
        self.sim.allow_phantom_patient_id_mismatch = 'true'
        with self.assertRaisesRegex(ValueError, 'must be Boolean'):
            self.sim.compute_dose()
        self.assertFalse(Path(self.sim.output_dir).exists())

    def test_scanning_magnet_opt_in_forwarded_and_recorded(self):
        from test_scanning_magnets import magnet_beam
        self.sim.allow_bdl_scanning_magnets = True
        self.bdl.smx = 2000.
        self.bdl.smy = 1800.
        with patch('flashmc.simulation.plan_header', return_value=(self.source, [magnet_beam()], {})) as reader:
            with self.assertLogs('flashmc.inputs', level='WARNING'):
                result = self.sim.compute_dose()
        self.assertTrue(reader.call_args.kwargs['allow_bdl_scanning_magnets'])
        manifest = json.loads((result.output_dir/'run.json').read_text())
        self.assertEqual(manifest['scanning_magnet_validation']['beam_numbers'], [1])
        cfg = json.loads((result.output_dir/'case.json').read_text())
        self.assertTrue(cfg['input']['allow_bdl_scanning_magnets'])

    def test_invalid_settings_preserve_previous_configuration(self):
        self.sim.configure(primaries=10000)
        with self.assertRaises(ValueError):
            self.sim.configure(primaries=0)
        self.assertEqual(self.sim.settings.primaries, 10000)
        with self.assertRaises(TypeError):
            self.sim.configure(nonexistent_field=1)


class TestNaming(unittest.TestCase):
    def test_reject_invalid_names(self):
        for name in ('', ' ', '../Escape', 'sub/dir', r'sub\dir', 'CT', 'ct',
                     'config', 'AUX', 'CON.txt', 'LPT1', 'Dose.dcm', 'Dose.mhd',
                     'bad?', 'bad.', 'bad ', '.', '..', 'Döse'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ExportNames.resolve(name)

    def test_reject_same_dose_and_let_stems(self):
        with self.assertRaises(ValueError):
            ExportNames.resolve('Dose150', 'DOSE150')

    def test_default_names(self):
        self.assertEqual(ExportNames.resolve().files(export_rt_dose=True, compute_let=True),
                         {'dose_npy':'dose_gy.npy', 'dose_mhd':'dose_gy.mhd',
                          'dose_raw':'dose_gy.raw', 'rt_dose':'RD_MCsquare.dcm',
                          'let_npy':'let.npy','let_mhd':'let.mhd','let_raw':'let.raw'})


if __name__ == '__main__':
    unittest.main()
