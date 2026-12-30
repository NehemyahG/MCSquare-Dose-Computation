"""DICOM preflight and native OpenTPS object loading (static PBS only)."""
from pathlib import Path
import logging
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


def dicom_identity_status(plan_header, ct_header):
    """Compare identity tags without recording or printing patient identifiers.

    A blank value is never a match, even if both datasets have blank values.
    Study and frame UIDs are compared exactly; changing identifiers does not
    establish geometric registration.
    """
    def tag_value(ds, key):
        value = getattr(ds, key, None)
        if value is None or not str(value).strip():
            return None
        return str(value)

    status = {}
    for key in ('FrameOfReferenceUID', 'StudyInstanceUID', 'PatientID'):
        ct_value = tag_value(ct_header, key)
        plan_value = tag_value(plan_header, key)
        if ct_value is None and plan_value is None:
            status[key] = 'missing in both'
        elif ct_value is None:
            status[key] = 'missing in CT'
        elif plan_value is None:
            status[key] = 'missing in RT Ion Plan'
        else:
            status[key] = 'match' if ct_value == plan_value else 'mismatch'
    return status


def validate_plan_identity(plan_header, ct_header, *,
                           allow_phantom_patient_id_mismatch=False):
    """Strictly validate identity unless explicitly confirmed synthetic phantom.

    The opt-in is an attestation by the researcher that both datasets represent
    the same synthetic phantom. It does not establish geometric registration
    and never permits a missing or different study/frame UID.
    """
    if not isinstance(allow_phantom_patient_id_mismatch, bool):
        raise ValueError('allow_phantom_patient_id_mismatch must be Boolean')
    status = dicom_identity_status(plan_header, ct_header)
    summary = '; '.join(f'{key}={state}' for key, state in status.items())
    if any(status[key] != 'match' for key in ('FrameOfReferenceUID', 'StudyInstanceUID')):
        raise ValueError(
            'CT and RT Ion Plan frame/study validation failed: ' + summary +
            '. Export the correctly registered CT and RT Ion Plan together.'
        )
    if status['PatientID'] != 'match':
        if not allow_phantom_patient_id_mismatch:
            raise ValueError(
                'CT and RT Ion Plan PatientID must match: ' + summary +
                '. For a verified matching SYNTHETIC phantom only, set '
                'allow_phantom_patient_id_mismatch=True and export_rt_dose=False. '
                'Otherwise export the matching CT and RT Ion Plan.'
            )
        logging.getLogger(__name__).warning(
            'SYNTHETIC PHANTOM ONLY: PatientID validation exception (%s). '
            'Study and frame UIDs match; physical alignment still requires '
            'independent verification. Linked RT Dose export is prohibited '
            'while identity is inconsistent.', status['PatientID'])
    return status


def validate_scanning_magnets(beam, *, allow_bdl_scanning_magnets=False):
    """Recognize only a fixed RayStation MagnetX/MagnetY PBS nozzle pair.

    MCsquare uses spot positions and the BDL's commissioned beam optics, not
    an explicit magnetic field map. The caller must confirm the BDL corresponds
    to this exact nozzle. Never allow a scatterer or variable magnet setup.
    Return whether this beam contains the supported pair.
    """
    if not isinstance(allow_bdl_scanning_magnets, bool):
        raise ValueError('allow_bdl_scanning_magnets must be Boolean')
    devices = list(getattr(beam, 'LateralSpreadingDeviceSequence', []))
    count = int(getattr(beam, 'NumberOfLateralSpreadingDevices', 0) or 0)
    cps = list(getattr(beam, 'IonControlPointSequence', []))
    if not count and not devices:
        if any(getattr(cp, 'LateralSpreadingDeviceSettingsSequence', []) for cp in cps):
            raise ValueError('Lateral spreading settings reference undeclared devices')
        return False
    if count != len(devices):
        raise ValueError('Lateral spreading device count does not match its sequence')
    ids = [str(getattr(d, 'LateralSpreadingDeviceID', '')).casefold() for d in devices]
    types = [str(getattr(d, 'LateralSpreadingDeviceType', '')) for d in devices]
    if count != 2 or set(ids) != {'magnetx', 'magnety'} or any(t != 'MAGNET' for t in types):
        raise ValueError('Unsupported lateral spreading device: only the fixed MagnetX/MagnetY MAGNET pair is supported')
    if not allow_bdl_scanning_magnets:
        raise ValueError('MagnetX/MagnetY detected. For a verified synthetic phantom, confirm the '
                         'BDL is commissioned for this exact PBS nozzle and set allow_bdl_scanning_magnets=True')
    # Explicitly require the static, modulated proton geometry even when used standalone.
    if (getattr(beam, 'RadiationType', ''), getattr(beam, 'ScanMode', ''),
            getattr(beam, 'BeamType', '')) != ('PROTON', 'MODULATED', 'STATIC'):
        raise ValueError('Scanning magnet exception requires static modulated proton PBS')
    numbers = [int(d.LateralSpreadingDeviceNumber) for d in devices]
    if len(set(numbers)) != 2 or not cps:
        raise ValueError('Duplicate magnet device numbers or missing control points')
    # DICOM requires initial settings and allows unchanged settings to inherit.
    # RayStation exports IN for non-Sumitomo-wobbling settings; any other
    # setting is rejected rather than interpreted as an equivalent BDL model.
    distances = {}
    for i, cp in enumerate(cps):
        settings = list(getattr(cp, 'LateralSpreadingDeviceSettingsSequence', []))
        refs = [int(item.ReferencedLateralSpreadingDeviceNumber) for item in settings]
        if len(set(refs)) != len(refs) or any(ref not in numbers for ref in refs):
            raise ValueError('Invalid lateral spreading device setting references')
        if i == 0 and set(refs) != set(numbers):
            raise ValueError('Both magnets require explicit initial control-point settings')
        for ref, item in zip(refs, settings):
            if str(getattr(item, 'LateralSpreadingDeviceSetting', '')) != 'IN':
                raise ValueError('Unsupported scanning magnet setting: expected fixed IN')
            wet = getattr(item, 'LateralSpreadingDeviceWaterEquivalentThickness', None)
            if wet is not None and (not np.isfinite(float(wet)) or abs(float(wet)) > 1e-6):
                raise ValueError('Nonzero magnet water-equivalent thickness cannot be modeled by this exception')
            distance = getattr(item, 'IsocenterToLateralSpreadingDeviceDistance', None)
            if distance is not None:
                distance = float(distance)
                if not np.isfinite(distance) or distance < 0:
                    raise ValueError('Invalid scanning magnet distance')
                if ref in distances and not np.isclose(distance, distances[ref], rtol=0, atol=1e-3):
                    raise ValueError('Changing magnet geometry is not supported')
                distances[ref] = distance
    return True


def scanning_magnet_model_record(beams, bdl, *, allow_bdl_scanning_magnets=False):
    """Require a BDL with valid X/Y source distances for recognized magnets.

    This checks model metadata, not actual commissioning or equality with the
    mechanical distance to a magnet edge. Those are distinct quantities.
    """
    used = [int(beam.BeamNumber) for beam in beams if
            validate_scanning_magnets(beam, allow_bdl_scanning_magnets=allow_bdl_scanning_magnets)]
    if not used:
        return None
    try:
        smx, smy = float(bdl.smx), float(bdl.smy)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError('Selected BDL must specify SMX and SMY virtual source distances') from exc
    if not np.isfinite([smx, smy]).all() or min(smx, smy) <= 0:
        raise ValueError('Selected BDL has invalid SMX/SMY virtual source distances')
    logging.getLogger(__name__).warning(
        'RESEARCH ONLY: fixed PBS MagnetX/MagnetY represented by selected BDL optics; '
        'caller has confirmed exact machine/nozzle match. No explicit magnetic field transport. '
        'Independently validate off-axis spot geometry and dose.')
    return {'mode': 'fixed_MagnetX_MagnetY_via_BDL', 'user_confirmed_matching_bdl': True,
            'beam_numbers': used, 'bdl_smx_mm': smx, 'bdl_smy_mm': smy}


def plan_header(path, ct_header, *, allow_phantom_patient_id_mismatch=False,
                allow_bdl_scanning_magnets=False):
    import pydicom
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    if str(ds.SOPClassUID) != ION_UID:
        raise ValueError('Provide RT Ion Plan (RP), not RT Dose (RD) or photon RT Plan')
    validate_plan_identity(ds, ct_header,
                           allow_phantom_patient_id_mismatch=allow_phantom_patient_id_mismatch)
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
        for name in ('Blocks','Compensators','Boli','Wedges','RangeModulators'):
            if int(getattr(b,'NumberOf'+name,0) or 0):
                raise ValueError(f'Unsupported accessory: {name}')
        for name in ('IonBlockSequence','IonRangeCompensatorSequence','ReferencedBolusSequence','IonWedgeSequence','GeneralAccessorySequence','ApplicatorSequence'):
            if getattr(b,name,[]):
                raise ValueError(f'Unsupported accessory: {name}')
        validate_scanning_magnets(b, allow_bdl_scanning_magnets=allow_bdl_scanning_magnets)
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
