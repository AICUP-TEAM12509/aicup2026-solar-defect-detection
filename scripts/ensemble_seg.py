"""Multiple segmentation models + TTA -> internal predictions with lineage."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import yaml
from aicup_solar.schema import samples_from_json,samples_to_json
from aicup_solar.segmentation import predict

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    config=yaml.safe_load(a.config.read_text(encoding='utf-8'))
    if not config.get('ensemble_models'):raise ValueError('ensemble_models is required')
    config.setdefault('tta',['identity'])
    samples=samples_from_json(a.data.read_text(encoding='utf-8'))
    predictions=predict(samples,config,None,Path(__file__).resolve().parents[1])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(samples_to_json(predictions),encoding='utf-8')

if __name__=='__main__':main()
