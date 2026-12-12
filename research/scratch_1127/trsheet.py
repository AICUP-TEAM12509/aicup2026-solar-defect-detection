import json,glob,os,sys
import numpy as np,cv2
root=glob.glob(r"D:\aicup-solar\data\9_16_train_set\extracted\**\train",recursive=True)[0]
ks=sys.argv[2:]; tiles=[]
for k in ks:
    d=json.load(open(os.path.join(root,"EO","label",k+".json"),encoding="utf-8"))
    im=cv2.imdecode(np.fromfile(os.path.join(root,"EO","image",k+".jpg"),np.uint8),1)
    for s in d["shapes"]:
        if s["label"]!="crack": continue
        p=np.array(s["points"],float); x0,y0=p.min(0); x1,y1=p.max(0); pad=.25*max(x1-x0,y1-y0)
        x0,y0=int(max(0,x0-pad)),int(max(0,y0-pad)); x1,y1=int(min(im.shape[1],x1+pad)),int(min(im.shape[0],y1+pad))
        c=im[y0:y1,x0:x1].copy(); cv2.polylines(c,[(p-[x0,y0]).astype(np.int32)],True,(0,0,255),2)
        s_=240/max(c.shape[:2]); c=cv2.resize(c,None,fx=s_,fy=s_); t=np.zeros((260,240,3),np.uint8); t[:c.shape[0],:c.shape[1]]=c
        cv2.putText(t,k[-4:]+" "+s["reason"][:0],(2,255),0,.45,(255,255,255),1); tiles.append(t)
while len(tiles)%6: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]))
