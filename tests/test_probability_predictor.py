import os,json
from pathlib import Path
import numpy as np
import torch
import pytest
import yaml
from aicup_solar.probability_predictor import native_probabilities


@pytest.mark.parametrize('shape',[(128,128),(129,257),(255,129),(301,400)])
def test_interpolation_lattice_matches_native_binary(shape):
    from ultralytics.utils.ops import process_mask_native
    torch.manual_seed(4)
    proto=torch.randn(4,32,48)
    coefficients=torch.randn(3,4)
    h,w=shape
    boxes=torch.tensor([[.2,.3,w-1.7,h-2.4],[10,4,w/2,h/2],[0,0,w,h]])
    expected=process_mask_native(proto,coefficients,boxes,shape).bool()
    actual=native_probabilities(proto,coefficients,boxes,shape)>.5
    torch.testing.assert_close(actual,expected)


@pytest.mark.slow
def test_real_probability_vs_standard_channels_and_aspect_ratios():
    from ultralytics import YOLO
    from aicup_solar.synthetic import generate_samples
    from aicup_solar.segmentation import input_image
    from aicup_solar.seg_ensemble import predict_probabilities
    root=Path(os.environ.get('AICUP_DATA_ROOT','D:/aicup-solar' if os.name=='nt' else '/mnt/d/aicup-solar'))
    four=sorted(root.glob('runs/wp4-native-*/train/weights/best.pt'),key=lambda p:p.stat().st_mtime)[-1]
    config=yaml.safe_load(Path('configs/seg_native.yaml').read_text())
    records=[]
    for channels,weights in [(3,root/'yolo11n-seg.pt'),(4,four)]:
        settings=config|dict(tta=['identity'],inputs=config['inputs'][:1] if channels==3 else config['inputs'])
        for shape in [(128,128),(129,257),(255,129)]:
            sample=generate_samples(1,size=shape,seed=7)[0]
            image,_=input_image(sample,settings)
            source=image[...,::-1].copy() if channels==3 else image
            opts={k:v for k,v in settings['prediction'].items() if k not in ('min_area','simplify_tolerance','mask_threshold')}
            opts['rect']=False # native-mask path now deliberately uses fixed training canvas
            standard=YOLO(str(weights)).predict(source,verbose=False,retina_masks=True,**opts)[0]
            probabilities=predict_probabilities([sample],settings,weights)[0]
            candidates=[d for d in probabilities if (d.probability>.5).any()]
            count=0 if standard.masks is None else len(standard.masks.data)
            assert count>0 and len(candidates)==count
            for detection,bbox,mask,cls in zip(candidates,standard.boxes.xyxy,standard.masks.data,standard.boxes.cls):
                np.testing.assert_allclose(detection.bbox,bbox.cpu().numpy(),atol=1e-5,rtol=0)
                assert detection.label==standard.names[int(cls)]
                actual=detection.dense()>.5;expected=mask.cpu().numpy()!=0
                union=np.logical_or(actual,expected).sum();intersection=np.logical_and(actual,expected).sum()
                iou=float(intersection/union) if union else 1.
                assert iou>=.99999
                records.append(dict(channels=channels,shape=list(shape),iou=iou,different_pixels=int((actual!=expected).sum())))
    output=root/'runs/wp5-probability-equivalence.json'
    output.write_text(json.dumps(records,indent=2))
    print('PROBABILITY_PARITY',json.dumps(dict(instances=len(records),minimum_iou=min(r['iou'] for r in records))))
