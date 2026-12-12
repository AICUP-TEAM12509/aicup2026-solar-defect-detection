import sys
from ultralytics import YOLO
def main():
    for s in ("o", "h"):
        r = YOLO(sys.argv[1]).val(data=f"D:/aicup-solar/runs/wp55s/val_{s}.yaml", imgsz=640, batch=16, device=0, verbose=False, plots=False, workers=2)
        print("VAL", s, "P %.3f R %.3f mAP50 %.3f" % (r.box.mp, r.box.mr, r.box.map50), flush=True)
if __name__ == "__main__":
    main()
