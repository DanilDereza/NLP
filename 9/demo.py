import re
import argparse
import matplotlib.pyplot as plt

from pathlib import Path
from ultralytics import YOLO


parser = argparse.ArgumentParser(description="Детекция филиппинских блюд")
parser.add_argument("run", nargs="?", default="yolo11s_train", help="Имя папки обучения в runs")
run = parser.parse_args().run

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "runs" / run
DEMO_DIR = ROOT / "solutions" / run.replace("_train", "") / "by_class"
curve = (TRAIN_DIR / "BoxF1_curve.svg").read_text()
CONF = float(re.search(r"% at (\d+\.\d+)", curve).group(1))

model = YOLO(TRAIN_DIR / "weights/best.pt")
results = model.predict(DEMO_DIR, device=0, imgsz=640, batch=16, conf=CONF, iou=0.7, verbose=False)

for start in range(0, len(results), 12):
    fig, axes = plt.subplots(3, 4, figsize=(12, 11))
    for ax in axes.flat:
        ax.axis("off")

    for ax, result in zip(axes.flat, results[start:start + 12]):
        dish = Path(result.path).stem
        ax.imshow(result.plot()[..., ::-1])
        ax.set_title(f"Разметка: {dish}\nНайдено объектов: {len(result.boxes)}")

    plt.tight_layout()
    plt.show()
