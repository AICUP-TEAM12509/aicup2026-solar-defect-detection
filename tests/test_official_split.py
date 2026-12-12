from dataclasses import replace
import pytest
from aicup_solar.synthetic import generate_samples
from aicup_solar.official_split import group_folds,statistics


def test_group_partitions_keep_modalities_together_and_require_coverage():
    samples=generate_samples(6)
    paired=[replace(s,sample_id=s.sample_id+'-'+m,metadata=s.metadata|dict(frame_id=s.sample_id,modality=m)) for s in samples for m in ['EO','IR']]
    groups=sorted({s.group_id for s in paired});folds=group_folds(paired,[[g] for g in groups])
    for fold in folds:
        assert {paired[i].group_id for i in fold.train_indices}.isdisjoint({paired[i].group_id for i in fold.val_indices})
        assert statistics(paired,fold)['validation']['images']==2*statistics(paired,fold)['validation']['frames']
    with pytest.raises(ValueError):group_folds(paired,[[groups[0]]])
    with pytest.raises(ValueError):group_folds(paired,[[g] for g in groups]+[[groups[0]]])
    with pytest.raises(ValueError,match='lacks'):group_folds(paired,[[g] for g in groups],['nonexistent-synthetic-label'])
