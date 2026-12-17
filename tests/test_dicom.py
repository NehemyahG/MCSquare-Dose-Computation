"""Synthetic DICOM tests (pydicom required)."""
import numpy as np
import pytest
pydicom=pytest.importorskip('pydicom')
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
from flashmc.geometry import Grid, Volume
from flashmc.dicom_export import write_research_rt_dose
from flashmc.inputs import ION_UID


def test_rt_dose_geometry_and_reference(tmp_path):
    plan=Dataset()
    plan.SOPClassUID=ION_UID
    plan.SOPInstanceUID=generate_uid()
    plan.StudyInstanceUID=generate_uid()
    plan.FrameOfReferenceUID=generate_uid()
    plan.PatientName='Synthetic^Phantom'
    plan.PatientID='PHANTOM'
    fg=Dataset(); fg.FractionGroupNumber=1
    plan.FractionGroupSequence=[fg]
    grid=Grid((2,3,4),(1.,2.,3.),(-5.,-10.,-15.))
    vol=Volume(np.arange(24,dtype=float).reshape(4,3,2)/10,grid,str(plan.FrameOfReferenceUID))
    path=tmp_path/'RD.dcm'
    write_research_rt_dose(path,vol,plan,'course',1)
    rd=pydicom.dcmread(path)
    assert rd.FrameOfReferenceUID==plan.FrameOfReferenceUID
    assert rd.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID==plan.SOPInstanceUID
    assert rd.DoseUnits=='GY' and rd.DoseType=='PHYSICAL' and rd.DoseSummationType=='PLAN'
    assert list(rd.PixelSpacing)==[2,1]
    assert list(rd.GridFrameOffsetVector)==[0,3,6,9]
    assert np.allclose(rd.pixel_array*rd.DoseGridScaling,vol.data,atol=1e-7)
