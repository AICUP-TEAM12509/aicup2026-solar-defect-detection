"""Spawn-safe mixtures; synthetic-only never indexes a real positive crop."""
from pathlib import Path
import numpy as np
import torch
from .crop_bank import IndexedBank
from . import module_cls as mc


class GeneratedCrops(torch.utils.data.Dataset):
    def __init__(self,real_path,indices,labels,generated,length,seed,ratio,synthetic_only=False):
        self.real=IndexedBank(real_path,indices);self.y=np.asarray(labels);self.length=length;self.seed=seed
        self.pools=[np.flatnonzero(self.y==i) for i in [0,1]];self.ratio=ratio;self.synthetic_only=synthetic_only
        self.generated=None if generated is None else IndexedBank(Path(generated)/'x.npy',np.arange(len(np.load(Path(generated)/'y.npy'))))
        gy=np.zeros(0,int) if generated is None else np.load(Path(generated)/'y.npy')
        self.generated_pools=[np.flatnonzero(gy==i) for i in [0,1]]
        if synthetic_only and self.y.any():raise ValueError('Synthetic-only real pool must contain no positives')
        if not 0<=ratio<=1:raise ValueError('Invalid generation fraction')
    def __len__(self):return self.length
    def __getitem__(self,item):
        rng=np.random.default_rng([self.seed,item,int(torch.randint(0,2**31-1,(1,)))])
        positive=int(rng.random()<.3)
        generated=(bool(positive) or rng.random()<.5) if self.synthetic_only else (self.ratio>0 and rng.random()<self.ratio)
        if generated:
            pool=self.generated_pools[positive]
            if not len(pool):raise ValueError('Missing generated label pool')
            crop=self.generated[int(pool[int(rng.integers(len(pool)))])];label=positive
        else:
            pool=self.pools[positive]
            if not len(pool):pool=next(x for x in self.pools if len(x))
            k=int(pool[int(rng.integers(len(pool)))]);crop=self.real[k];label=self.y[k]
        return torch.from_numpy(mc.augment(crop,rng,0.)),torch.tensor(float(label))
