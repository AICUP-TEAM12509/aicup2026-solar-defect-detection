"""Private offline reason scores; only aggregate provenance may enter git."""
import argparse,importlib.metadata,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.official_scoring import ChineseBERTScore


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/aicup-solar/runs/wp7'));p.add_argument('--model',type=Path,default=Path('D:/aicup-solar/weights/bert-base-chinese'));a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    samples=samples_from_json((a.root/'prepared/train.json').read_text(encoding='utf-8'))
    texts=sorted({i.text.strip() for s in samples for i in s.instances if i.label!='solar_panel' and i.text and i.text.strip()})
    start=time.perf_counter();scorer=ChineseBERTScore(a.model)
    candidates=[c for c in texts for r in texts];references=texts*len(texts)
    values=scorer.pairs(candidates,references).reshape(len(texts),len(texts))
    if not np.isfinite(values).all():raise RuntimeError('Nonfinite training BERTScore matrix')
    np.savez_compressed(a.root/'reason-matrix.npz',texts=np.array(texts),scores=values)
    # Synthetic strings only: validate identity, whitespace and zero-width semantics.
    synth='這是程式合成的測試句子。'
    identity=scorer(synth,[synth]);zero=scorer('\u200b',[synth])
    assert abs(identity-1)<1e-4 and zero< -1
    meta=dict(unique_texts=len(texts),pairs=len(texts)**2,seconds=time.perf_counter()-start,
      packages={k:importlib.metadata.version(k) for k in ['bert-score','transformers','torch']},
      model=json.loads((a.model/'provenance.json').read_text()),num_layers=8,lang='zh',idf=False,rescale_with_baseline=True,
      synthetic_identity=identity,synthetic_zero_width=zero,proxy_clusters=list(range(3,9)))
    (a.root/'reason-matrix-provenance.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
