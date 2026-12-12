import os,subprocess,sys
from pathlib import Path
import pytest
from aicup_solar.consensus import choose_candidates
from aicup_solar.text_pipeline import configured_scorer


def test_directed_medoid_and_hybrid_frequency():
    scorer=configured_scorer({'kind':'placeholder_exact'})
    sentence,detail=choose_candidates(['odd','same','same'],scorer,'same')
    assert sentence=='same' and detail['selected_index']==1 and len(detail['candidates'])==4
    assert choose_candidates(['first','second'],scorer)[0]=='first'
    with pytest.raises(ValueError):choose_candidates([],scorer)


@pytest.mark.slow
def test_real_consensus_generation_and_timing():
    root=os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar')
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/smoke_consensus.py'),'--root',root],check=True)
