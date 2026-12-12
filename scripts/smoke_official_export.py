"""Empty checker wiring only, never a model submission. python -I required."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml
from aicup_solar.official_data import read_test
from aicup_solar.official_export import OfficialExporter
from aicup_solar.schema import samples_to_json
from aicup_solar.provenance import attach,artifacts,config_sha
from aicup_solar.submission import export_submission


def main():
    if not sys.flags.isolated:raise RuntimeError('Use python -I')
    repo=Path(__file__).resolve().parents[1];config=yaml.safe_load((repo/'configs/official_paths.yaml').read_text())
    root=Path(config['output'])/f'checker-smoke-{time.time_ns()}';root.mkdir(parents=True)
    samples=read_test(config);source=dict(artifacts=artifacts([Path(__file__)]),config_sha256=config_sha(config),purpose='empty wiring only; NOT model predictions')
    predictions=attach(samples,'synthetic_empty_generator',source)
    path=root/'predictions.json';path.write_text(samples_to_json(predictions),encoding='utf-8')
    exporter=OfficialExporter(config['kit'])
    options=dict(max_text_length=500,require_text=False,require_confidence=False)
    export_submission(samples,path,exporter,root/'empty-checker-smoke.json',config=options,config_bytes=json.dumps(options).encode(),repo=repo,ledger=root/'ledger.jsonl')
    assert exporter.last_check['exit_code']==0
    (root/'check.json').write_text(json.dumps(exporter.last_check,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(checker_exit=0,images=len(samples),purpose='empty wiring only',root=str(root))))

if __name__=='__main__':main()
