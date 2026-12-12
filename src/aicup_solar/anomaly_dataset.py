"""Paired experiment sampling; every transplant donor stays inside training."""
from pathlib import Path
import numpy as np
import torch
from . import module_cls as mc
from .crop_bank import IndexedBank
from .anomaly_augment import transplant,strong_appearance,relative_view


class AnomalyCrops(torch.utils.data.Dataset):
    def __init__(self,bank,indices,labels,length,seed,modality,recipe='baseline',classes=1,context_indices=None,legacy_rng=False):
        self.bank=str(bank);self.indices=np.asarray(indices);self.x=IndexedBank(Path(bank)/'x.npy',indices)
        self.y=np.asarray(labels);self.length=length;self.seed=seed;self.modality=modality;self.recipe=recipe;self.classes=classes
        self.groups=np.load(Path(bank)/'groups.npy')[indices]
        self.binary=np.load(Path(bank)/'rows.npy')[indices,2]
        self.pools=[np.flatnonzero(self.y==i) for i in range(2 if classes==1 else classes)]
        self._refs=None
        self.legacy_rng=legacy_rng
        self.context_indices=np.asarray(context_indices if context_indices is not None else indices)
        self.context=IndexedBank(Path(bank)/'x.npy',self.context_indices)
        self.context_groups=np.load(Path(bank)/'groups.npy')[self.context_indices]
        self.context_binary=np.load(Path(bank)/'rows.npy')[self.context_indices,2]
        self.context_pools={}
        if recipe=='swap':
            for group in np.unique(self.context_groups):
                for binary in [0,1]:
                    pool=np.flatnonzero((self.context_groups==group)&(self.context_binary==binary))
                    if len(pool):self.context_pools[(str(group),binary)]=pool
    def __len__(self):return self.length
    def __getstate__(self):return self.__dict__|{'_refs':None}
    def select(self,item,nonce):
        rng=np.random.default_rng([self.seed,item,nonce,0])
        return self.choose(rng)
    def choose(self,rng):
        if self.classes==1:
            pool=self.pools[int(rng.random()<.3)]
            if not len(pool):pool=next(p for p in self.pools if len(p))
        else:
            pools=[p for p in self.pools if len(p)];pool=pools[int(rng.integers(len(pools)))]
        return int(pool[int(rng.integers(len(pool)))])
    def __getitem__(self,item):
        nonce=int(torch.randint(0,2**31-1,(1,)))
        if getattr(self,'legacy_rng',False):
            augment=np.random.default_rng([self.seed,item,nonce]);k=self.choose(augment)
        else:
            k=self.select(item,nonce);augment=np.random.default_rng([self.seed,item,nonce,2])
        crop=self.x[k];extra=np.random.default_rng([self.seed,item,nonce,1])
        if self.recipe=='swap' and extra.random()<.5:
            eligible=[key for key in self.context_pools if key[0]!=self.groups[k] and key[1]!=self.binary[k]]
            if eligible:
                pool=self.context_pools[eligible[int(extra.integers(len(eligible)))]]
                crop=transplant(crop,self.context[int(extra.choice(pool))])
        if self.recipe=='relative':
            if self._refs is None:self._refs=np.load(Path(self.bank)/'peers.npy',mmap_mode='r')
            crop=relative_view(crop,self._refs[self.indices[k]])
        if self.recipe=='strong':crop=strong_appearance(crop,extra,self.modality)
        return torch.from_numpy(mc.augment(crop,augment,0.)),torch.tensor(float(self.y[k]))
