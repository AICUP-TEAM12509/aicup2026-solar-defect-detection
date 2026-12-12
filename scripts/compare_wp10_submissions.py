"""Inference-only scene counts; no test labels, fitting or image generation."""
import argparse,json,sys,re
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aicup_solar.schema import samples_from_json
from aicup_solar.module_split import read_rgb
from aicup_solar.thermal_palette import undo_palette
from aicup_solar import provenance


def main():
    p=argparse.ArgumentParser();p.add_argument('--names',nargs='+',required=True);a=p.parse_args()
    if not sys.flags.isolated:p.error('Use python -I')
    if any(not re.fullmatch('[A-Za-z0-9_-]+',x) for x in a.names):p.error('Invalid submission name')
    root=Path('D:/aicup-solar/runs/wp7/submissions');datasets={}
    for name in ['sub03']+a.names:
        path=root/name/'predictions.json';datasets[name]={s.sample_id:s for s in samples_from_json(path.read_text(encoding='utf-8'))}
    base=datasets['sub03'];groups=defaultdict(list);palettes=Counter();color_images=0
    for key,sample in base.items():
        rgb=read_rgb(sample.images['image'].uri);foreground=rgb.max(2)>10
        colorful=bool(foreground.any() and (((rgb.max(2)-rgb.min(2)>10)&foreground).sum()/foreground.sum()>.1))
        modality=sample.metadata['modality'];color=('pseudocolor' if modality=='IR' else 'color') if colorful else 'gray'
        n=len(sample.instances);density='under10' if n<10 else '10to49' if n<50 else '50plus'
        groups[modality+'/all'].append(key);groups[f'{modality}/{color}/{density}'].append(key)
        if modality=='IR':
            _,metadata=undo_palette(rgb);palettes[metadata['palette']]+=1;color_images+=int(colorful)
    result={};geometry_equal={}
    for name,data in datasets.items():
        if set(data)!=set(base):raise ValueError('Submission sample IDs differ')
        same=all([x.polygon.wkb for x in data[k].instances]==[x.polygon.wkb for x in base[k].instances] for k in base)
        geometry_equal[name]=same
        if not same:raise ValueError('Expected the same frozen geometry for scene-count comparison')
        result[name]={group:dict(images=len(keys),objects=dict(Counter(x.label for k in keys for x in data[k].instances)),
                                images_with_anomaly=sum(any(x.label!='solar_panel' for x in data[k].instances) for k in keys)) for group,keys in groups.items()}
    files={}
    for name in a.names:
        summary=json.loads((root/name/'summary.json').read_text(encoding='utf-8'));path=root/name/f'{name}.json'
        if summary['checker']['exit_code']!=0 or summary['sha256']!=provenance.file_sha(path):raise ValueError('Official checker/hash not verified')
        files[name]=dict(sha256=summary['sha256'],objects=summary['objects'],checker_exit_code=0)
    nonmono=sum(palettes[k] for k in ['jet','turbo']);unknown=palettes['unknown-luminance'];total=sum(palettes.values())
    output=dict(files=files,scene_counts=result,geometry_equal=geometry_equal,
                test_ir_palette_audit=dict(images=total,color_images=color_images,palettes=dict(palettes),known_nonmonotonic=nonmono,unknown=unknown,
                                          unsupported_fraction=(nonmono+unknown)/total if total else None),
                note='Automatic inference-only audit after parameters fixed; approximate LUT identity, no test labels or per-image edits')
    target=Path('D:/aicup-solar/runs/wp10/submission-comparison.json');target.write_text(json.dumps(output,indent=1),encoding='utf-8');print(json.dumps(output))


if __name__=='__main__':main()
