import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def test_relative_dataset_switches_epoch_bank_without_outer_indices(tmp_path):
    spec=importlib.util.spec_from_file_location('wp14_runner_test',Path(__file__).parents[1]/'scripts/wp14_relative_cnn.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for epoch in [0,1]:
        folder=tmp_path/'banks'/f'gt-e{epoch:02d}';folder.mkdir(parents=True)
        rgb=np.zeros((3,96,160,3),np.uint8);rgb[0]=50+epoch*100;rgb[2]=50+epoch*100;rgb[1]=255
        np.save(folder/'x.npy',rgb);np.save(folder/'fields.npy',np.zeros((3,32,48,2),np.float16))
    epoch=SimpleNamespace(value=0)
    data=module.TrainDataset(tmp_path,np.array([0,2]),np.array([0,1],np.float32),'relative_palette',8,42,epoch)
    first=[data[i] for i in range(8)]
    assert max(float(v[0].max()) for v in first)<.3
    epoch.value=1;second=[data[i] for i in range(8)]
    assert max(float(v[0].max()) for v in second)>.5
    epoch.value=0
    for i,(x,y) in enumerate(first):
        xx,yy=data[i];np.testing.assert_array_equal(x,xx);assert y==yy
