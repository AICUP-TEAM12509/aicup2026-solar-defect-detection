import glob,cv2,numpy as np,json,sys
R='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/'
out={}
for mod in ['EO','IR']:
    fs=sorted(glob.glob(R+f'**/{mod}/**/*.jpg',recursive=True))
    ims=[cv2.imdecode(np.fromfile(f,np.uint8),cv2.IMREAD_GRAYSCALE) for f in fs]
    sm=[cv2.resize(i,(640,int(640*i.shape[0]/i.shape[1]))) for i in ims]
    th=np.stack([cv2.resize(i,(48,36)).astype(np.float32).ravel() for i in ims]); th-=th.mean(1,keepdims=True); th/=np.linalg.norm(th,axis=1,keepdims=True)+1e-6
    S=th@th.T; np.fill_diagonal(S,-1)
    orb=cv2.ORB_create(2000); kd=[orb.detectAndCompute(i,None) for i in sm]
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    linked=set(); good=[]
    for a in range(len(fs)):
        for b in np.argsort(-S[a])[:6]:
            if (b,a) in linked or kd[a][1] is None or kd[b][1] is None: continue
            m=[p[0] for p in bf.knnMatch(kd[a][1],kd[b][1],k=2) if len(p)==2 and p[0].distance<.75*p[1].distance]
            if len(m)<20: continue
            A=np.float32([kd[a][0][x.queryIdx].pt for x in m]); B=np.float32([kd[b][0][x.trainIdx].pt for x in m])
            H,mask=cv2.findHomography(A,B,cv2.RANSAC,4.0)
            if H is None: continue
            inl=int(mask.sum())
            if inl>=60:
                linked.add((a,b)); good.append((int(a),int(b),inl))
    deg=np.zeros(len(fs),int)
    for a,b,_ in good: deg[a]+=1; deg[b]+=1
    out[mod]=dict(n=len(fs),pairs=len(good),frames_with_overlap=int((deg>0).sum()),inliers_median=float(np.median([g[2] for g in good])) if good else 0)
    print(mod,out[mod],flush=True)
