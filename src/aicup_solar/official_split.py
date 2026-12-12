"""Explicit group partitions; no frame-level fallback for real competition data."""
from collections import Counter
from .split import Fold


def group_folds(samples,partitions,required_labels=()):
    groups={s.group_id for s in samples}
    flat=[g for part in partitions for g in part]
    if None in groups or len(flat)!=len(set(flat)) or set(flat)!=groups:
        raise ValueError('Partitions must cover every group exactly once')
    result=[]
    for part in partitions:
        val=tuple(i for i,s in enumerate(samples) if s.group_id in part)
        train=tuple(i for i,s in enumerate(samples) if s.group_id not in part)
        if not train or not val:raise ValueError('Empty train/validation fold')
        present={i.label for j in val for i in samples[j].instances}
        if not set(required_labels)<=present:raise ValueError('Validation fold lacks required labels')
        result.append(Fold(train,val))
    return result


def statistics(samples,fold):
    def describe(indices):
        chosen=[samples[i] for i in indices]
        return dict(images=len(chosen),frames=len({s.metadata.get('frame_id',s.sample_id) for s in chosen}),
            groups=sorted({s.group_id for s in chosen}),gt=dict(Counter(i.label for s in chosen for i in s.instances)),
            per_modality={m:dict(Counter(i.label for s in chosen if s.metadata.get('modality')==m for i in s.instances)) for m in ['EO','IR']})
    return dict(train=describe(fold.train_indices),validation=describe(fold.val_indices))
