import sys, numpy as np, cv2
T='D:/aicup-solar/data/9_30_test_set/extracted/9_30_test_set/test/IR/image/'
ims=[]
for n in sys.argv[2:]:
    im=cv2.imdecode(np.fromfile(T+n,dtype=np.uint8),cv2.IMREAD_COLOR)
    im=cv2.resize(im,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
    cv2.putText(im,n,(4,16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
    ims.append(im)
cv2.imencode('.jpg',np.hstack(ims),[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(sys.argv[1])
