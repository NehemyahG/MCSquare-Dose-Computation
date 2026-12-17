"""Export a physical-dose DICOM object linked to the source plan."""
import numpy as np
from .geometry import AXIAL

DOSE_UID = "1.2.840.10008.5.1.4.1.1.481.2"

def write_research_rt_dose(path, volume, plan_ds, scope, fraction_group):
    """Export a new physical-dose RT Dose linked to the unmodified source ion plan.

    Only for phantom research and interoperability testing. Not a clinical IOD
    certification. New UIDs are generated; no reference-dose pixel data copied.
    """
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from pydicom.valuerep import DSfloat
    from datetime import datetime
    if plan_ds is None or str(plan_ds.FrameOfReferenceUID) != volume.frame_uid:
        raise ValueError("RT Dose export requires a matched source RT Ion Plan")
    if scope == "course" and len(plan_ds.FractionGroupSequence) != 1:
        raise ValueError("Course RT Dose export requires single-group source plan")
    g = volume.grid
    if g.size[2] < 2 or max(g.size[:2]) > 65535 or np.any(volume.data < 0):
        raise ValueError("Unsupported RT Dose grid")
    uid = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = DOSE_UID
    meta.MediaStorageSOPInstanceUID = uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = DOSE_UID
    ds.SOPInstanceUID = uid
    ds.StudyInstanceUID = plan_ds.StudyInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = volume.frame_uid
    # Retain only the standard patient/study linkage attributes; keep output private.
    for tag in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "StudyDate", "StudyTime", "ReferringPhysicianName", "StudyID", "AccessionNumber", "PositionReferenceIndicator"):
        setattr(ds, tag, getattr(plan_ds, tag, ""))
    if hasattr(plan_ds, "SpecificCharacterSet"):
        ds.SpecificCharacterSet = plan_ds.SpecificCharacterSet
    ds.Modality = "RTDOSE"
    ds.SeriesNumber = 900
    ds.InstanceNumber = 1
    ds.Manufacturer = "Research prototype"
    ds.SeriesDescription = "MCsquare physical dose - RESEARCH ONLY"
    ds.DoseComment = "Uncommissioned MCsquare research output; not for clinical use"
    now = datetime.now()
    ds.InstanceCreationDate = ds.ContentDate = now.strftime("%Y%m%d")
    ds.InstanceCreationTime = ds.ContentTime = now.strftime("%H%M%S")
    ds.DoseUnits, ds.DoseType = "GY", "PHYSICAL"
    ds.DoseSummationType = "PLAN" if scope == "course" else "FRACTION_SESSION"
    ref = Dataset()
    ref.ReferencedSOPClassUID = plan_ds.SOPClassUID
    ref.ReferencedSOPInstanceUID = plan_ds.SOPInstanceUID
    if scope == "fraction":
        fg = Dataset()
        fg.ReferencedFractionGroupNumber = fraction_group
        ref.ReferencedFractionGroupSequence = [fg]
    ds.ReferencedRTPlanSequence = [ref]
    # pydicom DS auto-format ensures values fit the DICOM 16-character limit.
    dsval = lambda x: DSfloat(float(x), auto_format=True)
    ds.ImageOrientationPatient = [dsval(x) for x in AXIAL]
    ds.ImagePositionPatient = [dsval(x) for x in g.origin]
    ds.PixelSpacing = [dsval(g.spacing[1]), dsval(g.spacing[0])]
    ds.SliceThickness = dsval(g.spacing[2])
    ds.GridFrameOffsetVector = [dsval(i * g.spacing[2]) for i in range(g.size[2])]
    ds.FrameIncrementPointer = [0x3004000C]
    ds.Rows, ds.Columns, ds.NumberOfFrames = g.size[1], g.size[0], g.size[2]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 32, 32, 31, 0
    scale = max(float(volume.data.max()) / (2**31 - 1), 1e-12)
    ds.DoseGridScaling = dsval(scale)
    ds.PixelData = np.rint(volume.data / float(ds.DoseGridScaling)).astype("<u4").tobytes()
    ds.save_as(path, write_like_original=False)
