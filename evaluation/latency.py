"""Median CPU latency per image (preprocessing, model and NMS), batch 1."""
import argparse
import statistics
import time
from pathlib import Path

import yaml


CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cfg = CONFIG["latency"]
    p.add_argument("--model", required=True, help="weights file, e.g. yolov8n.pt")
    p.add_argument("--image", help="test image; random noise if not given")
    p.add_argument("--threads", type=int, default=cfg["threads"])
    p.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    p.add_argument("--runs", type=int, default=cfg["runs"])
    p.add_argument("--warmup", type=int, default=cfg["warmup"])
    args = p.parse_args()

    import numpy as np
    import torch
    from ultralytics import YOLO

    model = YOLO(args.model)
    source = args.image or np.random.default_rng(0).integers(
        0, 256, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
    settings = dict(imgsz=args.imgsz, rect=False, device="cpu", conf=cfg["conf"], verbose=False)

    model.predict(source, **settings)    # builds the predictor, which may reset threads
    torch.set_num_threads(args.threads)  # so the limit is set after it
    for _ in range(args.warmup):
        model.predict(source, **settings)

    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        model.predict(source, **settings)
        times.append((time.perf_counter() - start) * 1000)

    times.sort()
    print(f"threads: {torch.get_num_threads()} | imgsz: {args.imgsz} | runs: {args.runs}")
    print(f"median: {statistics.median(times):.1f} ms | 90th percentile: "
          f"{times[int(0.9 * (len(times) - 1))]:.1f} ms")


if __name__ == "__main__":
    main()
