"""Synthetic header validation tests; no patient data or engine required."""
import unittest
from types import SimpleNamespace

from flashmc.inputs import dicom_identity_status, validate_plan_identity


def header(**overrides):
    tags = dict(FrameOfReferenceUID='1.2.3', StudyInstanceUID='1.2.4',
                PatientID='PHANTOM_001')
    tags.update(overrides)
    return SimpleNamespace(**tags)


class TestDicomIdentity(unittest.TestCase):
    def test_matching_tags(self):
        self.assertEqual(validate_plan_identity(header(), header()), {
            'FrameOfReferenceUID':'match', 'StudyInstanceUID':'match',
            'PatientID':'match'})

    def test_missing_ids_distinguished(self):
        for plan, ct, expected in [
            (header(PatientID=None), header(), 'missing in RT Ion Plan'),
            (header(), header(PatientID=''), 'missing in CT'),
            (header(PatientID=''), header(PatientID=' '), 'missing in both'),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(dicom_identity_status(plan, ct)['PatientID'], expected)
                with self.assertRaisesRegex(ValueError, expected):
                    validate_plan_identity(plan, ct)

    def test_strict_error_reports_matches_without_raw_ids(self):
        with self.assertRaises(ValueError) as error:
            validate_plan_identity(header(PatientID='PHANTOM_OTHER'), header())
        message = str(error.exception)
        self.assertIn('FrameOfReferenceUID=match', message)
        self.assertIn('StudyInstanceUID=match', message)
        self.assertIn('PatientID=mismatch', message)
        self.assertNotIn('PHANTOM_OTHER', message)
        self.assertNotIn('PHANTOM_001', message)

    def test_explicit_phantom_exception_allows_only_patientid(self):
        with self.assertLogs('flashmc.inputs', level='WARNING') as log:
            result = validate_plan_identity(header(PatientID='OTHER'), header(),
                     allow_phantom_patient_id_mismatch=True)
        self.assertEqual(result['PatientID'], 'mismatch')
        self.assertIn('SYNTHETIC PHANTOM ONLY', log.output[0])
        self.assertNotIn('OTHER', log.output[0])

    def test_even_matching_missing_uids_rejected(self):
        for key in ('StudyInstanceUID', 'FrameOfReferenceUID'):
            for value in ('', None, ' '):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, 'frame/study validation failed'):
                        validate_plan_identity(header(**{key:value}), header(**{key:value}),
                            allow_phantom_patient_id_mismatch=True)

    def test_invalid_flag_is_rejected(self):
        for value in ('true', 1, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'must be Boolean'):
                    validate_plan_identity(header(), header(),
                        allow_phantom_patient_id_mismatch=value)


if __name__ == '__main__':
    unittest.main()
