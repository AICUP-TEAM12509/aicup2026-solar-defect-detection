"""WP55 phase 2: fine-tune the wp28 masked PV-HSD YOLO11s on a render-augmented set.  Usage: wp55_train.py <runs/wpXX> <name>"""
import sys
from ultralytics import YOLO


def main():
    root, name = sys.argv[1], sys.argv[2]
    m = YOLO("D:/aicup-solar/runs/wp28/y11s-masked/weights/best.pt")
    m.train(data=f"{root}/pvhsd.yaml", epochs=25, batch=16, imgsz=640, project=root, name=name, exist_ok=False,
            optimizer="SGD", lr0=0.003, warmup_epochs=1, close_mosaic=5, patience=10, seed=0, workers=4, hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
            degrees=0.0, translate=0.1, scale=0.5, flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.0, device=0, verbose=False, plots=False)


if __name__ == "__main__":
    main()
