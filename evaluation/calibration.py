"""Detection calibration error (D-ECE) on a list of images in YOLO format.

A detection is correct if it matches an unused true box of the same class
with IoU >= 0.5. Higher-confidence detections are matched first.
"""
import argparse
import os
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())
CLASSES = CONFIG["classes"]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, truths, iou_thr=0.5):
    """preds: [(class, conf, box)], truths: [(class, box)] -> [(class, conf, correct)]."""
    used, out = set(), []
    for cls, conf, box in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = None, iou_thr
        for i, (t_cls, t_box) in enumerate(truths):
            if i not in used and t_cls == cls:
                v = iou(box, t_box)
                if v >= best_iou:
                    best, best_iou = i, v
        if best is not None:
            used.add(best)
        out.append((cls, conf, best is not None))
    return out


def ece(results, bins=10):
    """Size-weighted mean of |mean confidence - precision| over confidence bins."""
    groups = [[] for _ in range(bins)]
    for _, conf, correct in results:
        groups[min(int(conf * bins), bins - 1)].append((conf, correct))
    total = len(results)
    if total == 0:
        return float("nan")
    return sum(abs(sum(c for c, _ in g) - sum(ok for _, ok in g)) for g in groups) / total


def read_truths(image_path):
    """Boxes as normalized xyxy (IoU is the same as in pixels)."""
    head, name = os.path.split(image_path)
    label = os.path.join(os.path.dirname(head), "labels", os.path.splitext(name)[0] + ".txt")
    truths = []
    with open(label) as f:
        for line in f:
            if line.strip():
                cls, x, y, w, h = line.split()[:5]
                x, y, w, h = map(float, (x, y, w, h))
                truths.append((int(cls), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return truths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="weights file, e.g. best.pt")
    p.add_argument("--list", required=True, help="txt file of image paths, e.g. test_in.txt")
    cfg = CONFIG["calibration"]
    p.add_argument("--conf", type=float, default=cfg["conf"])
    p.add_argument("--iou", type=float, default=cfg["iou"])
    p.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    p.add_argument("--bins", type=int, default=cfg["bins"])
    p.add_argument("--batch", type=int, default=cfg["batch"])
    p.add_argument("--limit", type=int, help="use only N images spread over the list")
    args = p.parse_args()

    from ultralytics import YOLO

    with open(args.list) as f:
        paths = [line.strip() for line in f if line.strip()]
    if args.limit:
        paths = paths[::max(len(paths) // args.limit, 1)][:args.limit]

    model = YOLO(args.model)
    results = []
    for start in range(0, len(paths), args.batch):
        chunk = paths[start:start + args.batch]
        outputs = model.predict(chunk, conf=args.conf, imgsz=args.imgsz, verbose=False)
        for path, r in zip(chunk, outputs):
            preds = list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(),
                             r.boxes.xyxyn.tolist()))
            results += match(preds, read_truths(path), args.iou)

    print(f"images: {len(paths)} | detections: {len(results)} | conf >= {args.conf}")
    print(f"{'class':8}{'detections':>12}{'precision':>11}{'D-ECE':>8}")
    for i, name in [(None, "all")] + list(enumerate(CLASSES)):
        rows = [r for r in results if i is None or r[0] == i]
        precision = sum(r[2] for r in rows) / len(rows) if rows else float("nan")
        print(f"{name:8}{len(rows):>12}{precision:>11.3f}{ece(rows, args.bins):>8.3f}")
        
    groups = [[r for r in results if r[0] == i] for i in range(len(CLASSES))]
    groups = [g for g in groups if g]   # skip classes with no detections
    if groups:
        classwise = sum(len(g) * ece(g, args.bins) for g in groups) / len(results)
        print(f"class-wise D-ECE (weighted by detections): {classwise:.3f}")


if __name__ == "__main__":
    main()
