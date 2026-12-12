"""Spawn-safe indexed mmap crops: workers never pickle entire image banks."""
from pathlib import Path
import numpy as np


class IndexedBank:
    def __init__(self,path,indices):
        self.path=str(Path(path).resolve());self.indices=np.asarray(indices,dtype=np.int64);self._array=None
    def __len__(self):return len(self.indices)
    def __getitem__(self,item):
        if self._array is None:self._array=np.load(self.path,mmap_mode='r',allow_pickle=False)
        return self._array[self.indices[item]]
    def __getstate__(self):return dict(path=self.path,indices=self.indices,_array=None)


class RelativeBank(IndexedBank):
    def __getitem__(self,item):
        from .anomaly_augment import relative_view
        data=super().__getitem__(item)
        refs=np.load(Path(self.path).parent/'peers.npy',mmap_mode='r')
        indices=self.indices[item]
        if np.ndim(indices)==0:return relative_view(data,refs[indices])
        return np.stack([relative_view(x,refs[i]) for x,i in zip(data,indices)]) if len(indices) else data
