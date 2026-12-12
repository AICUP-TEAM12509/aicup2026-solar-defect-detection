import json,os,subprocess,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from shapely.geometry import box
from aicup_solar.schema import Sample,Instance
from aicup_solar.official_export import OfficialExporter
from aicup_solar.official_data import polygon


def test_private_assets_never_git_visible():
    repo=Path(__file__).resolve().parents[1]
    data='D:/aicup-solar/data' if os.name=='nt' else '/mnt/d/aicup-solar/data'
    subprocess.run([sys.executable,'-I',str(repo/'scripts/check_private_assets.py'),'--repo',str(repo),'--data',data],check=True)


def test_official_polygon_policy_is_not_make_valid():
    p=polygon([[0,0],[4,4],[4,0],[0,4]])
    assert p.area==4
    assert polygon([[5,6],[1,2]]).equals(box(1,2,5,6))
    assert polygon([[0,0],[1,0],[2,0]]).is_empty


def test_export_project_drops_only_unrepresented_fields():
    s=Sample('synthetic',{'image':np.zeros((20,20,3),np.uint8)},(20,20),[Instance(box(1,2,5,6),'solar_panel','synthetic-only',.8)],synthetic=True)
    exporter=OfficialExporter.__new__(OfficialExporter)
    projected=exporter.project([s])[0]
    assert projected.instances[0].text is None and projected.instances[0].confidence is None
    assert s.instances[0].confidence==.8


@pytest.mark.slow
def test_real_official_checker_export_and_ledger():
    if os.name!='nt':pytest.skip('Uses explicitly configured Windows read-only competition paths')
    repo=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-I',str(repo/'scripts/smoke_official_export.py')],check=True,cwd=repo)
