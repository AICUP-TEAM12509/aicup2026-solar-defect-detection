"""Synthetic 4000x3000/50 ROI memory estimate and actual compressed disk sizes.

Legacy dense data streams ONE frame at a time to avoid allocating a 2.4GB stack.
"""
import io,json,time,zipfile,argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from aicup_solar.schema import Sample
from aicup_solar.seg_ensemble import ProbabilityInstance,save_cache

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('D:/aicup-solar'))
    a=p.parse_args();out=a.root/'runs'/f'wp5-roi-{time.time_ns()}';out.mkdir(parents=True)
    h,w,n=3000,4000,50;rng=np.random.default_rng(4);detections=[]
    for i in range(n):
        x=4+(i%10)*350;y=4+(i//10)*500
        crop=np.zeros((260,260),np.float32);crop[2:-2,2:-2]=rng.random((256,256),dtype=np.float32)
        detections.append(ProbabilityInstance(crop,.8,'synthetic',(x+2,y+2,x+258,y+258),(x,y),(h,w)))
    sample=Sample('synthetic',{},(h,w),[])
    save_cache(out/'roi.npz',[sample],[detections])
    with zipfile.ZipFile(out/'dense.npz','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        with archive.open('m0.npy','w',force_zip64=True) as stream:
            np.lib.format.write_array_header_1_0(stream,dict(descr=np.dtype('float32').str,fortran_order=False,shape=(n,h,w)))
            frame=np.zeros((h,w),np.float32)
            for d in detections:
                frame.fill(0);x,y=d.origin
                frame[y:y+260,x:x+260]=d.probability
                stream.write(memoryview(frame).cast('B'))
    result=dict(shape=[h,w],detections=n,bbox=[256,256],border=2,
        dense_raw_bytes=n*h*w*4,roi_raw_bytes=sum(d.probability.nbytes for d in detections),
        dense_compressed_bytes=(out/'dense.npz').stat().st_size,
        roi_compressed_bytes=(out/'roi.npz').stat().st_size,
        note='Compressed ratio is synthetic-data dependent; ROI supports may grow when fusing shifted boxes')
    (out/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
