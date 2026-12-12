"""Private raw probabilities with frozen sentences; reassembly needs no models."""
import json
import numpy as np
from .schema import samples_to_json, samples_from_json
from .provenance import lineage


def dumps(samples, raw, sentences, config):
    validate(samples, raw)
    return json.dumps(dict(version=1, samples=samples_to_json(samples), raw=raw,
        sentences=[[a,b,t] for (a,b),t in sorted(sentences.items())], config=config), ensure_ascii=False, allow_nan=False)


def validate(samples, raw):
    if set(raw) != {s.sample_id for s in samples}: raise ValueError('Cache IDs mismatch')
    for s in samples:
        r=raw[s.sample_id]; n=len(s.instances)
        p=np.asarray(r['anomaly'],float); c=np.asarray(r['causes'],float)
        if p.shape!=(n,) or (n and c.shape!=(n,len(r['names']))): raise ValueError('Cache shape mismatch')
        if not np.isfinite(p).all() or not np.isfinite(c).all() or (p<0).any() or (p>1).any() or (c<0).any() or (c>1).any():
            raise ValueError('Invalid cache probability')


def loads(payload):
    d=json.loads(payload)
    if d['version']!=1: raise ValueError('Unsupported cache version')
    samples=samples_from_json(d['samples']); validate(samples,d['raw']); lineage(samples)
    return samples,d['raw'],{(a,b):t for a,b,t in d['sentences']},d['config']
