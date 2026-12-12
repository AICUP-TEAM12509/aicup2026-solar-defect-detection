"""Explicit prediction checkpoint choice and auditable training-run pointers."""
import json,os
from pathlib import Path


def resolve_checkpoint(checkpoint,mode,choice=None):
    root=Path(checkpoint)
    if mode=='baseline':
        if choice is not None:raise ValueError('best/last choice applies to VLM training runs only')
        return root
    index_path=root/'checkpoint_index.json'
    managed=index_path.exists() or (root/'last').is_dir() or (root/'best').is_dir()
    legacy=(root/'training-report.json').is_file()
    if managed or legacy:
        if choice not in ('best','last'):
            raise ValueError('Training run root requires explicit --checkpoint-choice best or last')
        if managed:
            if index_path.exists():
                index=json.loads(index_path.read_text(encoding='utf-8'))
                if index.get('format')!='aicup-checkpoints-v1':raise ValueError('Unknown checkpoint index format')
                selected=index.get(choice)
                if selected is None:raise ValueError(f'{choice} checkpoint unavailable (validation may be missing)')
                if selected['path']!=choice:raise ValueError('Invalid checkpoint index path')
            target=root/choice
        elif choice=='last':target=root # pre-WP4 legacy run, explicit acknowledgement
        else:raise ValueError('Legacy run has no best checkpoint')
        if not target.is_dir():raise FileNotFoundError(target)
        return target
    if choice is not None and root.name!=choice:
        raise ValueError('checkpoint-choice requires a run root or matching concrete directory')
    return root # explicit .../best, .../last, .../step-xxx or standalone adapter


def write_index(output,state,selection):
    root=Path(output)
    best=state['best']
    best_record=None
    if best is not None:
        if not (root/'best/adapter_model.safetensors').is_file():
            raise ValueError('Historical best artifact missing; preserve the complete run directory when resuming')
        metric=best['metric']
        best_record=dict(path='best',step=best['step'],metric=metric,
            score=-best['value'] if metric=='loss' else best['value'],direction='min' if metric=='loss' else 'max')
    index=dict(format='aicup-checkpoints-v1',root_adapter_semantics='last',status=state['status'],
        last=dict(path='last',step=state['step'],completed_epochs=state['epoch']),best=best_record,
        validation_selection={k:v for k,v in selection.items() if k!='text_indices'} if selection else None)
    temporary=root/'checkpoint_index.tmp'
    temporary.write_text(json.dumps(index,indent=2),encoding='utf-8')
    os.replace(temporary,root/'checkpoint_index.json')
    return index


def validation_plan(count,config):
    import numpy as np
    metric=config.get('selection_metric','loss')
    if metric not in ('loss','text_score'):raise ValueError('Invalid selection_metric')
    preview=config.get('validation_examples',4)
    if not isinstance(preview,int) or isinstance(preview,bool) or preview<1:raise ValueError('Invalid validation_examples')
    limit=config.get('validation_text_limit',None if metric=='text_score' else preview)
    if limit is not None and (not isinstance(limit,int) or isinstance(limit,bool) or limit<1):
        raise ValueError('Invalid validation_text_limit')
    if limit is None or limit>=count:indices=list(range(count))
    else:indices=sorted(np.random.default_rng(config['seed']).choice(count,limit,replace=False).tolist())
    return dict(metric=metric,seed=config['seed'],loss_scope='all_validation_tokens',population=count,text_count=len(indices),
        text_scope='all' if len(indices)==count else 'seeded_subset',text_indices=indices,
        preview_count=preview,text_is_selection_metric=metric=='text_score')
