"""Synthetic tests for fixed PBS scanning magnets; no actual transport."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from flashmc.inputs import validate_scanning_magnets, scanning_magnet_model_record


def magnet_beam():
    devices = [NS(LateralSpreadingDeviceID='Magnet'+axis, LateralSpreadingDeviceType='MAGNET',
                  LateralSpreadingDeviceNumber=i) for i, axis in enumerate('XY', 1)]
    settings = [NS(ReferencedLateralSpreadingDeviceNumber=i, LateralSpreadingDeviceSetting='IN',
                   IsocenterToLateralSpreadingDeviceDistance=1000.+i,
                   LateralSpreadingDeviceWaterEquivalentThickness=0.) for i in (1, 2)]
    return NS(BeamNumber=1, RadiationType='PROTON', ScanMode='MODULATED', BeamType='STATIC',
              NumberOfLateralSpreadingDevices=2, LateralSpreadingDeviceSequence=devices,
              IonControlPointSequence=[NS(LateralSpreadingDeviceSettingsSequence=settings), NS()])


class TestScanningMagnets(unittest.TestCase):
    def test_empty_accessories(self):
        self.assertFalse(validate_scanning_magnets(NS()))
        self.assertIsNone(scanning_magnet_model_record([], NS()))

    def test_fixed_pair_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'allow_bdl_scanning_magnets=True'):
            validate_scanning_magnets(magnet_beam())
        self.assertTrue(validate_scanning_magnets(magnet_beam(), allow_bdl_scanning_magnets=True))

    def test_reject_unknown_or_material_devices(self):
        for field, value in [('LateralSpreadingDeviceType', 'SCATTERER'),
                             ('LateralSpreadingDeviceID', 'Other')]:
            b = magnet_beam()
            setattr(b.LateralSpreadingDeviceSequence[0], field, value)
            with self.assertRaisesRegex(ValueError, 'Unsupported lateral spreading'):
                validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)

    def test_reject_non_static_or_non_modulated_beam(self):
        b = magnet_beam()
        b.ScanMode = 'NONE'
        with self.assertRaisesRegex(ValueError, 'static modulated proton PBS'):
            validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)

    def test_count_and_reference_validation(self):
        b = magnet_beam()
        b.NumberOfLateralSpreadingDevices = 1
        with self.assertRaisesRegex(ValueError, 'count'):
            validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)
        b = magnet_beam()
        b.IonControlPointSequence[0].LateralSpreadingDeviceSettingsSequence[0].ReferencedLateralSpreadingDeviceNumber = 99
        with self.assertRaisesRegex(ValueError, 'references'):
            validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)

    def test_initial_settings_required(self):
        b = magnet_beam()
        b.IonControlPointSequence[0].LateralSpreadingDeviceSettingsSequence.pop()
        with self.assertRaisesRegex(ValueError, 'explicit initial'):
            validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)

    def test_variable_setting_and_geometry_rejected(self):
        for field, value, message in [
            ('LateralSpreadingDeviceSetting', 'OUT', 'fixed IN'),
            ('IsocenterToLateralSpreadingDeviceDistance', 999., 'Changing magnet geometry'),
            ('LateralSpreadingDeviceWaterEquivalentThickness', 0.5, 'water-equivalent')]:
            b = magnet_beam()
            item = deepcopy(b.IonControlPointSequence[0].LateralSpreadingDeviceSettingsSequence[0])
            setattr(item, field, value)
            b.IonControlPointSequence[1].LateralSpreadingDeviceSettingsSequence = [item]
            with self.assertRaisesRegex(ValueError, message):
                validate_scanning_magnets(b, allow_bdl_scanning_magnets=True)

    def test_bdl_record_and_invalid_distances(self):
        with self.assertLogs('flashmc.inputs', level='WARNING'):
            record = scanning_magnet_model_record([magnet_beam()], NS(smx=2000., smy=1800.),
                                                    allow_bdl_scanning_magnets=True)
        self.assertEqual(record['beam_numbers'], [1])
        self.assertEqual(record['bdl_smx_mm'], 2000.)
        for bdl in [NS(), NS(smx=0., smy=1.), NS(smx=float('nan'), smy=1.)]:
            with self.assertRaisesRegex(ValueError, 'BDL'):
                scanning_magnet_model_record([magnet_beam()], bdl, allow_bdl_scanning_magnets=True)

    def test_reject_truthy_string(self):
        with self.assertRaisesRegex(ValueError, 'Boolean'):
            validate_scanning_magnets(magnet_beam(), allow_bdl_scanning_magnets='true')


if __name__ == '__main__':
    unittest.main()
