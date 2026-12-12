"""Format-independent preflight + exporter protocol. No official format known."""
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Protocol
import math
import portalocker
from .schema import validate_sample,samples_from_json,samples_to_json
from .ledger import append_record
from .provenance import lineage


class SubmissionExporter(Protocol):
    name: str
    def export(self,predictions,path:Path): ...
    def read(self,path:Path,references): ...


class InternalJSONExporter:
    """DEMO of OUR schema, NOT an official competition submission."""
    name='internal-json-demo-not-official'
    def export(self,predictions,path): path.write_text(samples_to_json(predictions),encoding='utf-8')
    def read(self,path,references): return samples_from_json(path.read_text(encoding='utf-8'))


def validate_predictions(expected,predictions,config):
    maximum=config['max_text_length']
    tolerance=config.get('coordinate_tolerance',0)
    if not isinstance(maximum,int) or isinstance(maximum,bool) or maximum<1:
        raise ValueError('max_text_length must be a positive integer (our policy, not official)')
    if not math.isfinite(tolerance) or tolerance<0: raise ValueError('Invalid coordinate_tolerance')
    def index(samples):
        output={}
        for sample in samples:
            sample=validate_sample(sample,repair=False)
            if sample.sample_id in output: raise ValueError(f'duplicate sample ID {sample.sample_id!r}')
            output[sample.sample_id]=sample
        return output
    truth,pred=index(expected),index(predictions)
    if truth.keys()!=pred.keys():
        raise ValueError(f'Prediction ID mismatch: missing={sorted(truth.keys()-pred.keys())}, extra={sorted(pred.keys()-truth.keys())}')
    for identity,sample in pred.items():
        if sample.size!=truth[identity].size: raise ValueError(f'{identity}: image size mismatch')
        h,w=sample.size
        for j,instance in enumerate(sample.instances):
            prefix=f'{identity} instance {j}'
            x0,y0,x1,y1=instance.polygon.bounds
            if min(x0,y0)<-tolerance or x1>w+tolerance or y1>h+tolerance:
                raise ValueError(f'{prefix}: polygon outside image bounds')
            if config.get('require_text',True) and (instance.text is None or not instance.text.strip()):
                raise ValueError(f'{prefix}: text must be nonempty')
            if instance.text is not None and len(instance.text)>maximum:
                raise ValueError(f'{prefix}: text exceeds {maximum} Unicode codepoints')
            if config.get('require_confidence',True) and instance.confidence is None:
                raise ValueError(f'{prefix}: finite confidence required')
    return True


def assert_roundtrip(original,restored,config):
    validate_predictions(original,restored,config)
    restored={s.sample_id:s for s in restored}
    geometry_tolerance=config.get('roundtrip_geometry_tolerance',0)
    score_tolerance=config.get('roundtrip_score_tolerance',0)
    if not all(math.isfinite(v) and v>=0 for v in (geometry_tolerance,score_tolerance)):
        raise ValueError('Invalid roundtrip tolerance')
    for sample in original:
        remaining=list(restored[sample.sample_id].instances)
        for instance in sample.instances:
            match=None
            for index,candidate in enumerate(remaining):
                confidence_equal=(candidate.confidence is None and instance.confidence is None) or (
                    candidate.confidence is not None and instance.confidence is not None and
                    abs(candidate.confidence-instance.confidence)<=score_tolerance)
                if (candidate.label==instance.label and candidate.text==instance.text and confidence_equal and
                    instance.polygon.equals_exact(candidate.polygon,geometry_tolerance,normalize=True)):
                    match=index;break
            if match is None: raise ValueError(f'{sample.sample_id}: roundtrip changed an instance')
            remaining.pop(match)
        if remaining: raise ValueError(f'{sample.sample_id}: roundtrip added instances')


def export_submission(expected,predictions_path,exporter,output,*,config,config_bytes,repo,ledger):
    """Stage, roundtrip, publish, append artifact record. Never uploads anything.

    Model hashes must have been captured at inference time in reserved metadata.
    Cooperating writers serialize per output. A ledger error after publish leaves
    a valid artifact and raises; callers must reconcile instead of silently retry.
    """
    output,ledger=Path(output),Path(ledger)
    ledger.parent.mkdir(parents=True,exist_ok=True)
    details=dict(operation='export_submission',exporter=exporter.name,predictions_path=str(Path(predictions_path).resolve()))
    temporary=None
    try:
        payload=Path(predictions_path).read_bytes()
        details['predictions_sha256']=hashlib.sha256(payload).hexdigest()
        predictions=samples_from_json(payload.decode('utf-8'))
        validate_predictions(expected,predictions,config)
        details['model_lineage']=lineage(predictions)
        output.parent.mkdir(parents=True,exist_ok=True)
        with portalocker.Lock(str(output)+'.lock',mode='a',timeout=10):
            if output.exists(): raise FileExistsError(f'Refusing existing export: {output}')
            temporary=output.with_name(f'.{output.stem}.{uuid.uuid4().hex}.staging{output.suffix}')
            exporter.export(predictions,temporary)
            if not temporary.is_file(): raise ValueError('Exporter must produce one file')
            restored=exporter.read(temporary,expected)
            projected=exporter.project(predictions) if hasattr(exporter,'project') else predictions
            assert_roundtrip(projected,restored,config)
            artifact=temporary.read_bytes()
            os.replace(temporary,output)
            temporary=None
            details.update(status='success',output=str(output.resolve()),uploaded=False)
            return append_record(ledger,repo=repo,config=config_bytes,submission=artifact,
                notes=json.dumps(details,ensure_ascii=False,allow_nan=False))
    except Exception as exc:
        if temporary is not None and temporary.exists(): temporary.unlink()
        details.update(status='failed',error=repr(exc),output_exists=output.exists(),uploaded=False)
        append_record(ledger,repo=repo,config=config_bytes,notes=json.dumps(details,ensure_ascii=False,allow_nan=False))
        raise
