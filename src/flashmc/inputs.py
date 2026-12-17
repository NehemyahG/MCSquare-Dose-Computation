"""DICOM preflight and native OpenTPS object loading (static PBS only)."""
from pathlib import Path
import numpy as np
from .geometry import Grid, AXIAL

CT_UID = '1.2.840.10008.5.1.4.1.1.2'
ION_UID = '1.2.840.10008.5.1.4.1.1.481.8'
STRUCT_UID = '1.2.840.10008.5.1.4.1.1.481.3'


def ct_headers(folder, series_uid=None):
    import pydicom
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(root)
    groups = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        try:
            d = pydicom.dcmread(path, stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        if str(getattr(d, 'SOPClassUID', '')) == CT_UID:
            groups.setdefault(str(d.SeriesInstanceUID), []).append((path, d))
    if series_uid is None:
        if len(groups) != 1:
            raise ValueError(f'Found {len(groups)} CT series; select a single ct_series_uid')
        series_uid = next(iter(groups))
    if series_uid not in groups:
        raise ValueError('Selected CT series not found')
    rows = sorted(groups[series_uid], key=lambda pair: float(pair[1].ImagePositionPatient[2]))
    if len(rows) < 2:
        raise ValueError('At least two CT slices required')
    first = rows[0][1]
    frame = str(first.FrameOfReferenceUID)
    if not frame:
        raise ValueError('CT must have a frame of reference')
    positions = np.array([d.ImagePositionPatient for _, d in rows], float)
    dz = np.diff(positions[:, 2])
    if not np.isfinite(positions).all() or np.any(dz <= 0) or not np.allclose(dz, dz[0], atol=1e-3, rtol=0) or not np.allclose(positions[:, :2], positions[0, :2], atol=1e-4, rtol=0):
        raise ValueError('Nonuniform, duplicate or tilted slices are not supported')
    if len({str(d.SOPInstanceUID) for _, d in rows}) != len(rows):
        raise ValueError('Duplicate CT instances')
    for _, d in rows:
        if not np.allclose(np.array(d.ImageOrientationPatient, float), AXIAL, atol=1e-5, rtol=0) or getattr(d, 'PatientPosition', 'HFS') not in ('HFS', ''):
            raise ValueError('Only conventional axial head-first supine CT is supported')
        if (str(d.FrameOfReferenceUID) != frame or str(d.StudyInstanceUID) != str(first.StudyInstanceUID) or
            str(d.PatientID) != str(first.PatientID) or (d.Rows,d.Columns) != (first.Rows,first.Columns) or
            not np.allclose(np.array(d.PixelSpacing,float), np.array(first.PixelSpacing,float), atol=1e-5, rtol=0) or int(getattr(d,'NumberOfFrames',1)) != 1):
            raise ValueError('Inconsistent CT metadata')
        if not np.isfinite([float(d.RescaleSlope),float(d.RescaleIntercept)]).all() or float(d.RescaleSlope) == 0 or getattr(d,'RescaleType','HU') not in ('HU',''):
            raise ValueError('CT requires valid HU rescale metadata')
        # OpenTPS can use SliceThickness/SpacingBetweenSlices rather than slice positions.
        tag_spacing = getattr(d,'SpacingBetweenSlices',getattr(d,'SliceThickness',dz[0]))
        if not np.isclose(float(tag_spacing),dz[0],atol=1e-3,rtol=0):
            raise ValueError('CT header spacing disagrees with actual slice positions')
    grid = Grid((int(first.Columns),int(first.Rows),len(rows)),(float(first.PixelSpacing[1]),float(first.PixelSpacing[0]),float(dz[0])),tuple(positions[0]))
    return [str(p) for p,_ in rows], first, grid


def _angle_diff(a,b):
    return abs((float(a)-float(b)+180)%360-180)


def plan_header(path, ct_header):
    import pydicom
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    if str(ds.SOPClassUID) != ION_UID:
        raise ValueError('Provide RT Ion Plan (RP), not RT Dose (RD) or photon RT Plan')
    for key in ('FrameOfReferenceUID','StudyInstanceUID','PatientID'):
        if not str(getattr(ds,key,'')) or str(getattr(ds,key,'')) != str(getattr(ct_header,key,'')):
            raise ValueError(f'CT and RT Ion Plan {key} must match')
    for setup in getattr(ds,'PatientSetupSequence',[]):
        if getattr(setup,'PatientPosition','HFS') not in ('HFS',''):
            raise ValueError('Only HFS treatment geometry is supported')
    if len(ds.FractionGroupSequence) != 1:
        raise ValueError('Only one fraction group is supported')
    group = ds.FractionGroupSequence[0]
    if int(group.NumberOfFractionsPlanned)<1:
        raise ValueError('Invalid fraction count')
    refs = {int(r.ReferencedBeamNumber):float(r.BeamMeterset) for r in group.ReferencedBeamSequence}
    if not refs or len(refs)!=len(group.ReferencedBeamSequence) or not np.isfinite(list(refs.values())).all() or min(refs.values())<=0:
        raise ValueError('Invalid referenced beam metersets')
    beams = [b for b in ds.IonBeamSequence if int(b.BeamNumber) in refs]
    if len(beams)!=len(refs) or {int(b.BeamNumber) for b in beams}!=set(refs):
        raise ValueError('Referenced beam missing or repeated')
    for b in beams:
        if (b.RadiationType,b.ScanMode,b.BeamType,b.TreatmentDeliveryType,b.PrimaryDosimeterUnit)!=('PROTON','MODULATED','STATIC','TREATMENT','MU'):
            raise ValueError('Only static modulated PBS treatment beams in MU are supported')
        # Non-BDL accessories must never be silently ignored.
        for name in ('Blocks','Compensators','Boli','Wedges','LateralSpreadingDevices','RangeModulators'):
            if int(getattr(b,'NumberOf'+name,0) or 0):
                raise ValueError(f'Unsupported accessory: {name}')
        for name in ('IonBlockSequence','IonRangeCompensatorSequence','ReferencedBolusSequence','IonWedgeSequence','GeneralAccessorySequence','ApplicatorSequence'):
            if getattr(b,name,[]):
                raise ValueError(f'Unsupported accessory: {name}')
        rs = list(getattr(b,'RangeShifterSequence',[]))
        if len(rs)>1 or int(getattr(b,'NumberOfRangeShifters',0))!=len(rs) or any(r.RangeShifterType!='BINARY' for r in rs):
            raise ValueError('At most one binary BDL range shifter per beam is supported')
        cps = b.IonControlPointSequence
        first = cps[0]
        final = float(b.FinalCumulativeMetersetWeight)
        if not np.isfinite(final) or final<=0:
            raise ValueError('Invalid final cumulative meterset weight')
        weights_total = 0.
        cumulative = np.array([float(c.CumulativeMetersetWeight) for c in cps])
        if not np.isfinite(cumulative).all() or not np.isclose(cumulative[0],0,atol=1e-6) or not np.isclose(cumulative[-1],final,rtol=1e-5) or np.any(np.diff(cumulative)<-1e-6):
            raise ValueError('Invalid control-point cumulative metersets')
        for i,cp in enumerate(cps):
            for key in ('GantryAngle','PatientSupportAngle'):
                if hasattr(cp,key) and _angle_diff(getattr(cp,key),getattr(first,key))>1e-4:
                    raise ValueError('Moving gantry/couch not supported')
            if hasattr(cp,'IsocenterPosition') and not np.allclose(np.array(cp.IsocenterPosition,float),np.array(first.IsocenterPosition,float),atol=1e-4,rtol=0):
                raise ValueError('Moving isocenter not supported')
            for key in ('GantryPitchAngle','TableTopPitchAngle','TableTopRollAngle','BeamLimitingDeviceAngle'):
                if hasattr(cp,key) and _angle_diff(getattr(cp,key),0)>1e-4:
                    raise ValueError(f'Unsupported nonzero {key}')
            weights=np.asarray(getattr(cp,'ScanSpotMetersetWeights',[]),float).reshape(-1)
            if not np.isfinite(weights).all() or np.any(weights<0):
                raise ValueError('Invalid spot weights')
            w=float(weights.sum()); weights_total+=w
            increment=cumulative[i+1]-cumulative[i] if i+1<len(cps) else 0.
            if not np.isclose(w,increment,rtol=1e-4,atol=max(1e-6,final*1e-6)):
                raise ValueError('Spot weights disagree with control-point meterset increment')
            if w>0:
                if int(getattr(cp,'NumberOfPaintings',1))!=1:
                    raise ValueError('Multiple paintings are not validated in this version')
                pos=np.asarray(cp.ScanSpotPositionMap,float).reshape(-1)
                if len(weights)!=int(cp.NumberOfScanSpotPositions) or len(pos)!=2*len(weights) or not np.isfinite(pos).all():
                    raise ValueError('Invalid spot coordinates')
                if rs:
                    settings=list(getattr(cp,'RangeShifterSettingsSequence',[]))
                    if len(settings)!=1 or str(getattr(settings[0],'RangeShifterSetting','')) not in ('IN','OUT') or not hasattr(settings[0],'IsocenterToRangeShifterDistance'):
                        raise ValueError('Range shifter requires explicit IN/OUT and distance on every active control point')
        if not np.isclose(weights_total,final,rtol=1e-4,atol=1e-6):
            raise ValueError('Spot meterset does not match beam total')
    return ds, beams, refs


def match_imported_plan(plan, source_beams, refs, bdl):
    if plan is None or len(plan)!=len(source_beams):
        raise ValueError('OpenTPS did not import all referenced beams')
    # OpenTPS versions may expose PatientSupportAngle under a different name.
    # Preserve the original DICOM couch angle explicitly on the transport object.
    for beam, source in zip(plan, source_beams):
        first=source.IonControlPointSequence[0]
        if not np.isclose(float(beam.meterset),refs[int(source.BeamNumber)],rtol=1e-4,atol=1e-6):
            raise ValueError('Imported MU disagrees with DICOM BeamMeterset')
        if not np.allclose(np.asarray(beam.isocenterPosition,float),np.asarray(first.IsocenterPosition,float),atol=1e-4,rtol=0) or _angle_diff(beam.gantryAngle,first.GantryAngle)>1e-4:
            raise ValueError('Imported beam geometry disagrees with DICOM')
        beam.couchAngle=float(first.PatientSupportAngle)
        rs=list(getattr(source,'RangeShifterSequence',[]))
        if rs:
            matches=[r for r in bdl.rangeShifters if str(r.ID)==str(rs[0].RangeShifterID) and str(r.type).lower()=='binary']
            if len(matches)!=1:
                raise ValueError('Plan range shifter must match one binary range shifter in the selected BDL')
            beam.rangeShifter=[matches[0]]
            active=[cp for cp in source.IonControlPointSequence if np.asarray(getattr(cp,'ScanSpotMetersetWeights',[]),float).sum()>0]
            if len(active)!=len(beam):
                raise ValueError('Imported range-shifter control point count differs')
            for cp,layer in zip(active,beam):
                setting=cp.RangeShifterSettingsSequence[0]
                layer.rangeShifterSettings.rangeShifterSetting=str(setting.RangeShifterSetting)
                layer.rangeShifterSettings.isocenterToRangeShifterDistance=float(setting.IsocenterToRangeShifterDistance)
                layer.rangeShifterSettings.rangeShifterWaterEquivalentThickness=float(setting.RangeShifterWaterEquivalentThickness) if hasattr(setting,'RangeShifterWaterEquivalentThickness') else None
    # Use existing BDL objects; avoid silently creating an uncommissioned shifter.
    plan.rangeShifter=[]


def load_roi(path, name, ct_header, series_uid, dicom_io):
    import pydicom
    ds=pydicom.dcmread(path,stop_before_pixels=True)
    if str(ds.SOPClassUID)!=STRUCT_UID or str(ds.PatientID)!=str(ct_header.PatientID):
        raise ValueError('RT Structure Set does not match the CT patient')
    rois=[r for r in ds.StructureSetROISequence if str(r.ROIName)==name]
    if len(rois)!=1 or str(rois[0].ReferencedFrameOfReferenceUID)!=str(ct_header.FrameOfReferenceUID):
        raise ValueError('Select a unique ROI in the matching CT frame of reference')
    series={str(s.SeriesInstanceUID) for f in getattr(ds,'ReferencedFrameOfReferenceSequence',[]) for st in getattr(f,'RTReferencedStudySequence',[]) for s in getattr(st,'RTReferencedSeriesSequence',[])}
    if series and series_uid not in series:
        raise ValueError('RT Structure Set references a different CT series')
    struct=dicom_io.readDicomStruct(str(path))
    matches=[r for r in struct.contours if r.name==name]
    if len(matches)!=1:
        raise ValueError('Selected ROI could not be loaded as a unique contour')
    return matches[0]
