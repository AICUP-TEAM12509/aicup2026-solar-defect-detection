"""Preflight and DEMO internal JSON export; official adapter is not implemented."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml
from aicup_solar.schema import samples_from_json
from aicup_solar.submission import export_submission,InternalJSONExporter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();raw=a.config.read_bytes();config=yaml.safe_load(raw)
    if config['exporter']!='internal-json-demo':raise ValueError('Official exporter is not available')
    expected=samples_from_json(a.expected.read_text(encoding='utf-8'))
    record=export_submission(expected,a.predictions,InternalJSONExporter(),a.output,config=config['preflight'],
        config_bytes=raw,repo=Path(__file__).resolve().parents[1],ledger=config['ledger'])
    print(record['file_sha256'])

if __name__=='__main__':main()
