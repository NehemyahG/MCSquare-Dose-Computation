"""Unit tests use a fake OpenTPS calculator; no particle transport is performed."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from flashmc import DoseSettings, compute_objects
from flashmc.geometry import Grid, Volume, read_mhd, write_mhd
from flashmc.backend import dose_volume, check_plan_model


class FakeConfig:
    def __init__(self):
        self.config = {key: None for key in DoseSettings().native_options()}
    def __setitem__(self,key,value):
        self.config[key]=value


class FakeCalculator:
    @property
    def _mcsquareSimuDir(self):
        raise NotImplementedError
    @property
    def _doseComputationConfig(self):
        return FakeConfig()
    def _startMCsquare(self,opti=False):
        pass
    def __init__(self):
        self.output_dir=Path(self._mcsquareSimuDir)
        self.output_dir.joinpath('Outputs').mkdir()
    def setScoringParameters(self,scoringGridSize,scoringSpacing,scoringOrigin):
        self.grid=Grid(tuple(scoringGridSize),tuple(scoringSpacing),tuple(scoringOrigin))
    def _writeFilesToSimuDir(self):
        self.output_dir.joinpath('config.txt').write_text(json.dumps(self._config.config))
    def computeDose(self,ct,plan):
        self.ct=ct; self._plan=plan; self._config=self._doseComputationConfig
        self._writeFilesToSimuDir()
        return SimpleNamespace(gridSize=self.grid.size,spacing=self.grid.spacing,origin=self.grid.origin,
                               imageArray=np.arange(1,np.prod(self.grid.size)+1).reshape(self.grid.size)*plan.numberOfFractionsPlanned)
    def computeDoseAndLET(self,ct,plan):
        dose=self.computeDose(ct,plan)
        let=SimpleNamespace(gridSize=self.grid.size,spacing=self.grid.spacing,origin=self.grid.origin,imageArray=np.ones(self.grid.size))
        return dose,let
    def getSimulationProgress(self):
        return 10000,1.3


class Beam(list):
    isocenterPosition=[3.,4.,5.]
    gantryAngle=0.
    couchAngle=0.


class Plan(list):
    numberOfFractionsPlanned=3


def objects():
    ct=SimpleNamespace(gridSize=(4,5,6),spacing=(2.,2.,2.),origin=(0.,0.,0.),imageArray=np.zeros((4,5,6)),frameOfReferenceUID='1.2.3')
    layer=SimpleNamespace(nominalEnergy=150.,spotXY=np.array([[0.,0.]]),spotMUs=np.array([2.]))
    plan=Plan([Beam([layer])])
    bdl=SimpleNamespace(nominalEnergy=np.array([100.,200.]),computeMU2Protons=lambda e:1e8)
    return ct,plan,bdl,object()


def test_default_matches_opentps_dose_to_water():
    settings=DoseSettings()
    assert settings.native_options()['Dose_to_Water_conversion']=='OnlineSPR'
    assert settings.uncertainty_percent==0


@pytest.mark.parametrize('kwargs',[{'primaries':0},{'uncertainty_percent':-2},{'compute_uncertainty':False,'uncertainty_percent':2},{'max_primaries':2},{'dose_to_water':'GyRBE'},{'scoring_spacing_mm':[1,0,2]},{'threads':True}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError): DoseSettings(**kwargs)


def test_scoring_bounds_and_axis_order():
    ct=Grid((10,20,30),(2.,2.,2.),(0.,0.,0.))
    new=DoseSettings(scoring_spacing_mm=(4,4,4)).scoring_grid(ct)
    assert new.size==(5,10,15) and new.origin==(1.,1.,1.)
    with pytest.raises(ValueError): DoseSettings(scoring_size=(11,20,30)).scoring_grid(ct)
    with pytest.raises(ValueError): DoseSettings(scoring_origin_mm=(-1,0,0)).scoring_grid(ct)


def test_prepare(tmp_path):
    root=tmp_path/'prepare'
    result=compute_objects(*objects(),output_dir=root,settings=DoseSettings(primaries=10000,threads=4,uncertainty_percent=2),prepare_only=True,calculator_base=FakeCalculator)
    assert result==root
    assert json.loads((root/'config.txt').read_text())['Num_Threads']==4
    assert json.loads((root/'run.json').read_text())['status']=='prepared'
    assert not (root/'dose_gy.npy').exists()


def test_run_course_and_fraction(tmp_path):
    common=objects()
    course=compute_objects(*common,output_dir=tmp_path/'course',settings=DoseSettings(uncertainty_percent=2,compute_let=True),calculator_base=FakeCalculator)
    frac=compute_objects(*common,output_dir=tmp_path/'frac',settings=DoseSettings(dose_scope='fraction'),calculator_base=FakeCalculator)
    assert course.dose_gy.shape==(6,5,4)
    assert np.allclose(course.dose_gy,frac.dose_gy*3)
    assert course.dose_gy[0,0,1]==3*31 # xyz [1,0,0]
    assert np.array_equal(np.load(course.output_dir/'dose_gy.npy'),course.dose_gy)
    assert np.allclose(read_mhd(course.output_dir/'dose_gy.mhd').data,course.dose_gy)
    assert course.let is not None and (course.output_dir/'let.npy').exists()
    meta=json.loads((course.output_dir/'run.json').read_text())
    assert meta['status']=='completed' and meta['protons_per_fraction']==2e8 and meta['uncertainty_target_met'] is True
    with pytest.raises(FileExistsError): compute_objects(*common,output_dir=course.output_dir,calculator_base=FakeCalculator)


def test_outside_bdl_and_zero_dose_rejected():
    ct,plan,bdl,_=objects()
    plan[0][0].nominalEnergy=250.
    with pytest.raises(ValueError,match='outside the BDL'): check_plan_model(plan,bdl,Grid(ct.gridSize,ct.spacing,ct.origin))
    zero=SimpleNamespace(gridSize=(2,2,2),spacing=(1,1,1),origin=(0,0,0),imageArray=np.zeros((2,2,2)))
    with pytest.raises(ValueError,match='entirely zero'): dose_volume(zero,Grid((2,2,2),(1,1,1),(0,0,0)),None)


def test_dicom_without_source_rejected(tmp_path):
    with pytest.raises(ValueError,match='original'): compute_objects(*objects(),output_dir=tmp_path/'invalid',export_rt_dose=True,calculator_base=FakeCalculator)


def test_mhd_round_trip(tmp_path):
    grid=Grid((2,3,4),(1.,2.,3.),(-1.,-2.,-3.))
    volume=Volume(np.arange(24).reshape(4,3,2),grid)
    write_mhd(tmp_path/'dose.mhd',volume)
    recovered=read_mhd(tmp_path/'dose.mhd')
    assert recovered.grid.same_as(grid) and np.array_equal(recovered.data,volume.data)
