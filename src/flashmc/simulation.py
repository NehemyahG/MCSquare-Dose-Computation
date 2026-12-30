"""Public Python API and JSON-case runner. No comparison or optimization."""
from dataclasses import asdict, dataclass, field
from copy import deepcopy
from pathlib import Path
from importlib.metadata import version
import json
import numpy as np
from .settings import DoseSettings, integer, number
from .geometry import Grid, Volume, read_mhd, write_mhd
from .backend import load_engine, make_calculator, image_grid, dose_volume, check_plan_model
from .inputs import ct_headers, plan_header, match_imported_plan, load_roi, dicom_identity_status, scanning_magnet_model_record
from .dicom_export import write_research_rt_dose
from .outputs import ExportNames, validate_simulation_name


def _write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _path(base, val, *, directory=False):
    p=Path(val).expanduser()
    p=(p if p.is_absolute() else base/p).resolve()
    if not (p.is_dir() if directory else p.is_file()):
        raise FileNotFoundError(f'Required {"directory" if directory else "file"}: {p}')
    return p


def _keys(data, allowed, label):
    if not isinstance(data,dict):
        raise ValueError(f'{label} must be an object')
    unknown=set(data)-set(allowed)
    if unknown:
        raise ValueError(f'Unknown {label} keys: {sorted(unknown)}')


@dataclass
class DoseResult:
    dose: Volume                # physical Gy; array indexed [z,y,x]
    output_dir: Path
    let: Volume | None = None
    files: dict[str, Path] = field(default_factory=dict)  # final exports only

    @property
    def dose_gy(self):
        return self.dose.data


def compute_objects(ct, plan, beam_model, calibration, *, output_dir, settings=None,
                    overwrite_outside_roi=None, executable=None, source_plan=None,
                    export_rt_dose=False, prepare_only=False, calculator_base=None,
                    output_name=None, let_output_name=None, name=None, identity_validation=None, scanning_magnet_validation=None):
    """Compute an already-loaded OpenTPS CT/plan; convenient for geometry sweeps.

    The caller is responsible for matching CT, plan and machine if passing objects.
    DICOM export is only available when an original, unmodified source plan is supplied.
    Set prepare_only=True to generate native MCsquare inputs without running it.
    output_name is a filename stem (no extension); native engine names stay fixed.
    name is a descriptive simulation label stored in run.json.
    """
    settings=settings or DoseSettings()
    names=ExportNames.resolve(output_name, let_output_name)
    validate_simulation_name(name)
    if not isinstance(export_rt_dose, bool):
        raise ValueError('export_rt_dose must be Boolean')
    # Compute output names before loading the engine or creating any files.
    filenames=names.files(export_rt_dose=export_rt_dose, compute_let=settings.compute_let)
    root=Path(output_dir).expanduser().resolve()
    if (export_rt_dose and identity_validation is not None and
            identity_validation['status']['PatientID'] != 'match'):
        raise ValueError('Linked RT Dose export requires matching PatientID; set export_rt_dose=False')
    if export_rt_dose and source_plan is None:
        raise ValueError('RT Dose export requires an original, matched RT Ion Plan')
    if source_plan is not None and str(getattr(ct,'frameOfReferenceUID',''))!=str(source_plan.FrameOfReferenceUID):
        raise ValueError('CT and original RT Ion Plan frame must match')
    if executable is not None:
        executable=Path(executable).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(executable)
    if calculator_base is None:
        calculator_base=load_engine()[0]
    grid=image_grid(ct)
    if tuple(ct.imageArray.shape)!=grid.size or not np.isfinite(ct.imageArray).all():
        raise ValueError('Invalid CT volume or array shape')
    scoring=settings.scoring_grid(grid)
    delivered=check_plan_model(plan,beam_model,grid)
    # Never reuse or erase a preceding run.
    root.mkdir(parents=True,exist_ok=False)
    calc=make_calculator(calculator_base,root,settings,executable)
    calc.beamModel=beam_model
    calc.ctCalibration=calibration
    calc.overwriteOutsideROI=overwrite_outside_roi
    calc.setScoringParameters(scoringGridSize=list(scoring.size),scoringSpacing=list(scoring.spacing),scoringOrigin=list(scoring.origin))
    fractions=int(plan.numberOfFractionsPlanned)
    manifest={'status':'prepared','backend':'OpenTPS MCsquare', 'target_opentps_core':'3.0.1',
              'name':name,'planned_export_files':filenames,
              'settings':asdict(settings),'ct_grid_xyz':asdict(grid),'scoring_grid_xyz':asdict(scoring),
              'planned_fractions':fractions,'protons_per_fraction':delivered,
              'dose_units':'physical Gy','array_axis_order':'zyx',
              'frame_of_reference_uid':str(getattr(ct,'frameOfReferenceUID','')),
              'engine':str(executable) if executable else 'OpenTPS bundled MCsquare'}
    if identity_validation is not None:
        # Record only tag-match states, never the actual PatientID.
        manifest['dicom_identity_validation'] = identity_validation
    if scanning_magnet_validation is not None:
        manifest['scanning_magnet_validation'] = scanning_magnet_validation
    _write_json(root/'run.json',manifest)
    try:
        if prepare_only:
            # Preparation uses the exact same upstream serialization as computeDose.
            calc.ct=ct
            calc._plan=plan
            calc._roi=None
            calc._computeLETDistribution=settings.compute_let
            calc._config=calc._doseComputationConfig
            calc._writeFilesToSimuDir()
            return root
        let_image=None
        if settings.compute_let:
            dose_image,let_image=calc.computeDoseAndLET(ct,plan)
        else:
            dose_image=calc.computeDose(ct,plan)
        # OpenTPS already scales by delivered protons AND planned fractions.
        # Divide only for a requested per-fraction result; do not scale again.
        frame=str(getattr(ct,'frameOfReferenceUID','')) or None
        dose=dose_volume(dose_image,scoring,frame,fractions if settings.dose_scope=='fraction' else 1)
        # Save the calibrated physical dose, not the native MCsquare scoring array.
        np.save(root/filenames['dose_npy'],dose.data,allow_pickle=False)
        write_mhd(root/filenames['dose_mhd'],dose)
        let=None
        if settings.compute_let and let_image is None:
            raise RuntimeError('LET was requested but the calculator did not return it')
        if let_image is not None:
            if not image_grid(let_image).same_as(scoring,atol=1e-3):
                raise ValueError('LET grid differs from requested scoring grid')
            let=Volume(np.asarray(let_image.imageArray,float).transpose(2,1,0),scoring,frame)
            if np.any(let.data<0):
                raise ValueError('Negative LET values')
            np.save(root/filenames['let_npy'],let.data,allow_pickle=False)
            write_mhd(root/filenames['let_mhd'],let)
        if export_rt_dose:
            write_research_rt_dose(root/filenames['rt_dose'],dose,source_plan,settings.dose_scope,int(source_plan.FractionGroupSequence[0].FractionGroupNumber))
        # Check that all requested exports (including the MHD/RAW pairs) exist.
        exported={key:root/value for key,value in filenames.items()}
        if not all(path.is_file() for path in exported.values()):
            raise RuntimeError('One or more requested dose exports are missing')
        manifest.update(status='completed', export_files=filenames, maximum_dose_gy=float(dose.data.max()),
                        exported_rt_dose=export_rt_dose, let_exported=let is not None)
        # Actual achieved uncertainty is best read from the engine's native progress report.
        try:
            simulated,uncertainty=calc.getSimulationProgress()
            if np.isfinite(uncertainty) and uncertainty>=0:
                manifest['reported_uncertainty_percent']=float(uncertainty)
                manifest['uncertainty_target_met']=bool(uncertainty<=settings.uncertainty_percent) if settings.uncertainty_percent else None
            manifest['reported_simulated_primaries']=int(simulated)
        except (OSError,AttributeError,ValueError):
            pass
        _write_json(root/'run.json',manifest)
        return DoseResult(dose,root,let,exported)
    except Exception as exc:
        manifest.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        _write_json(root/'run.json',manifest)
        raise


def manual_plan(path, ct):
    """Create static PBS beams from JSON. Weights are absolute MU per fraction."""
    from opentps.core.data.plan import ProtonPlan, PlanProtonBeam, PlanProtonLayer
    spec=json.loads(Path(path).read_text(encoding='utf-8'))
    _keys(spec,('fractions','beams'),'manual plan')
    plan=ProtonPlan()
    plan.patient=ct.patient
    plan.scanMode='MODULATED'
    plan.numberOfFractionsPlanned=integer(spec.get('fractions',1),'fractions',1)
    for i,b in enumerate(spec['beams'],1):
        _keys(b,('name','gantry_deg','couch_deg','isocenter_lps_mm','layers'),'manual beam')
        beam=PlanProtonBeam()
        beam.id=i
        beam.name=b.get('name',f'Beam{i}')
        beam.gantryAngle=number(b['gantry_deg'],'gantry_deg',0,360)
        beam.couchAngle=number(b.get('couch_deg',0),'couch_deg',0,360)
        iso=b.get('isocenter_lps_mm','ct_center')
        beam.isocenterPosition=list(image_grid(ct).center if iso=='ct_center' else iso)
        for item in b['layers']:
            _keys(item,('energy_mev','spots'),'manual layer')
            layer=PlanProtonLayer()
            layer.nominalEnergy=number(item['energy_mev'],'energy_mev',positive=True)
            spots=np.asarray(item['spots'],float)
            if spots.ndim!=2 or spots.shape[1]!=3 or not len(spots) or not np.isfinite(spots).all() or np.any(spots[:,2]<=0):
                raise ValueError('Each manual spot must contain finite [x_mm,y_mm,MU] with positive MU')
            layer.appendSpot(spots[:,0],spots[:,1],spots[:,2])
            beam.appendLayer(layer)
        plan.appendBeam(beam)
    return plan


def run_case(case_file, *, output_dir=None, output_name=None, let_output_name=None,
             name=None, prepare_only=False):
    """Run a JSON case; input paths resolve relative to the case file.

    Keyword overrides use paths relative to the working directory. Existing
    JSON cases without output names retain the original filenames.
    """
    case_file=Path(case_file).expanduser().resolve()
    cfg=json.loads(case_file.read_text(encoding='utf-8'))
    return _run_config(cfg, base=case_file.parent, case_file=case_file,
                       output_dir=output_dir, output_name=output_name,
                       let_output_name=let_output_name, name=name,
                       prepare_only=prepare_only)


def _run_config(cfg, *, base, case_file=None, output_dir=None, output_name=None,
                let_output_name=None, name=None, prepare_only=False):
    """Shared loader for the JSON, command-line and class-based interfaces."""
    cfg=deepcopy(cfg)  # Never modify the caller's configuration.
    _keys(cfg,('name','input','beam_model','scanner','materials','simulation','output','engine_executable'),'case')
    inp=cfg['input']; out=cfg['output']; base=Path(base).resolve()
    _keys(inp,('ct','ct_format','ct_series_uid','plan','plan_format','rtstruct',
               'overwrite_outside_roi','allow_phantom_patient_id_mismatch','allow_bdl_scanning_magnets'),'input')
    allow_phantom_mismatch = inp.get('allow_phantom_patient_id_mismatch', False)
    if not isinstance(allow_phantom_mismatch, bool):
        raise ValueError('allow_phantom_patient_id_mismatch must be Boolean')
    inp['allow_phantom_patient_id_mismatch'] = allow_phantom_mismatch
    allow_magnets = inp.get('allow_bdl_scanning_magnets', False)
    if not isinstance(allow_magnets, bool):
        raise ValueError('allow_bdl_scanning_magnets must be Boolean')
    inp['allow_bdl_scanning_magnets'] = allow_magnets
    ct_format=inp.get('ct_format','dicom')
    plan_format=inp.get('plan_format','dicom')
    if allow_phantom_mismatch and (ct_format != 'dicom' or plan_format != 'dicom'):
        raise ValueError('The synthetic phantom PatientID exception requires DICOM CT and RT Ion Plan')
    if allow_magnets and (ct_format != 'dicom' or plan_format != 'dicom'):
        raise ValueError('BDL scanning magnet option requires DICOM CT and RT Ion Plan')
    export=out.get('export_rt_dose', plan_format=='dicom' and not allow_phantom_mismatch)
    if not isinstance(export,bool):
        raise ValueError('export_rt_dose must be Boolean')
    _keys(out,('directory','export_rt_dose','output_name','let_output_name'),'output')
    if output_name is not None:
        out['output_name']=output_name
    if let_output_name is not None:
        out['let_output_name']=let_output_name
    if name is not None:
        cfg['name']=name
    validate_simulation_name(cfg.get('name'))
    ExportNames.resolve(out.get('output_name'), out.get('let_output_name'))
    if output_dir is not None:
        out['directory']=str(Path(output_dir).expanduser().resolve())
    settings=DoseSettings(**cfg.get('simulation',{}))
    backend,dicom_io,mc_io,read_scanner=load_engine()
    bdl_path=_path(base,cfg['beam_model'])
    scanner=cfg['scanner']
    if scanner=='opentps_default':
        from opentps.core.processing.doseCalculation.doseCalculationConfig import DoseCalculationConfig
        scanner_path=Path(DoseCalculationConfig().scannerFolder).resolve()
        if not scanner_path.is_dir():
            raise FileNotFoundError(f'OpenTPS default scanner not found: {scanner_path}')
    else:
        scanner_path=_path(base,scanner,directory=True)
    materials=_path(base,cfg['materials'],directory=True) if cfg.get('materials') else 'default'
    bdl=mc_io.readBDL(str(bdl_path),materialsPath=str(materials))
    calibration=read_scanner(str(scanner_path),materialsPath=str(materials))
    plan_path=_path(base,inp['plan'])
    hdr=None; source_plan=None; roi=None; struct_path=None; identity_validation=None; scanning_magnet_validation=None
    if ct_format=='dicom':
        ct_path=_path(base,inp['ct'],directory=True)
        files,hdr,grid=ct_headers(ct_path,inp.get('ct_series_uid'))
        ct=dicom_io.readDicomCT(files)
        if not image_grid(ct).same_as(grid,atol=1e-3):
            raise ValueError('OpenTPS CT geometry differs from validated DICOM metadata')
    elif ct_format=='mhd':
        if plan_format!='manual':
            raise ValueError('MHD CT has no DICOM frame UID; use a manual plan or DICOM CT')
        from opentps.core.data import Patient
        from opentps.core.data.images import CTImage
        ct_path=_path(base,inp['ct'])
        v=read_mhd(ct_path)
        ct=CTImage(imageArray=v.data.transpose(2,1,0).copy(),origin=v.grid.origin,spacing=v.grid.spacing)
        ct.patient=Patient()
    else:
        raise ValueError('ct_format must be dicom or mhd')
    if plan_format=='dicom':
        source_plan,beams,refs=plan_header(
            plan_path, hdr, allow_phantom_patient_id_mismatch=allow_phantom_mismatch,
            allow_bdl_scanning_magnets=allow_magnets)
        scanning_magnet_validation=scanning_magnet_model_record(
            beams, bdl, allow_bdl_scanning_magnets=allow_magnets)
        status=dicom_identity_status(source_plan,hdr)
        identity_validation={'allow_phantom_patient_id_mismatch':allow_phantom_mismatch,
                             'status':status}
        # A dose object linked to a plan with inconsistent patient identity
        # is not safe for downstream import. Physical research arrays are OK.
        if status['PatientID'] != 'match' and export:
            raise ValueError('Linked RT Dose export blocked for inconsistent PatientID. '
                             'Set export_rt_dose=False to generate MHD/RAW and NumPy dose.')
        plan=dicom_io.readDicomPlan(str(plan_path))
        match_imported_plan(plan,beams,refs,bdl)
        if int(plan.numberOfFractionsPlanned)!=int(source_plan.FractionGroupSequence[0].NumberOfFractionsPlanned):
            raise ValueError('Imported fraction count differs from source plan')
        plan.patient=ct.patient
    elif plan_format=='manual':
        plan=manual_plan(plan_path,ct)
    else:
        raise ValueError('plan_format must be dicom or manual')
    if inp.get('overwrite_outside_roi') is not None:
        if hdr is None or not inp.get('rtstruct'):
            raise ValueError('Overwrite outside ROI requires matching DICOM CT and RT Structure Set')
        struct_path=_path(base,inp['rtstruct'])
        roi=load_roi(struct_path,inp['overwrite_outside_roi'],hdr,str(hdr.SeriesInstanceUID),dicom_io)
    dest=(base/Path(out['directory']).expanduser()).resolve()
    for path in (ct_path,scanner_path,materials):
        if isinstance(path,Path) and path.is_dir() and (dest==path or path in dest.parents):
            raise ValueError('Output directory must not be inside input CT/calibration/materials directories')
    exe=_path(base,cfg['engine_executable']) if cfg.get('engine_executable') else None
    result=compute_objects(ct,plan,bdl,calibration,output_dir=dest,settings=settings,
                           overwrite_outside_roi=roi,executable=exe,source_plan=source_plan,
                           export_rt_dose=export,prepare_only=prepare_only,calculator_base=backend,
                           output_name=out.get('output_name'),let_output_name=out.get('let_output_name'),
                           name=cfg.get('name'),identity_validation=identity_validation,
                           scanning_magnet_validation=scanning_magnet_validation)
    # Save effective paths and options so the run can be reproduced later.
    # Absolute paths are intentional: case.json lives in a new directory.
    inp.update(ct=str(ct_path),plan=str(plan_path))
    if inp.get('rtstruct'):
        inp['rtstruct']=str((base/Path(inp['rtstruct']).expanduser()).resolve())
    cfg.update(beam_model=str(bdl_path),scanner=str(scanner_path),
               materials=str(materials) if materials!='default' else None,
               engine_executable=str(exe) if exe else None,simulation=asdict(settings))
    out.update(directory=str(dest),export_rt_dose=export)
    _write_json(dest/'case.json',cfg)
    _write_json(dest/'inputs.json',{'case_file':str(case_file) if case_file else None,'ct':str(ct_path),'plan':str(plan_path),
                'beam_model':str(bdl_path),'scanner':str(scanner_path),'materials':str(materials),
                'opentps_core_version':version('opentps-core')})
    return result
