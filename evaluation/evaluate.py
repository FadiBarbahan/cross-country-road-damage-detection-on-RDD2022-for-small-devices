"""mAP per class on val or the test sets, and the held-out gap.

Copy the sets first:  python data_prep/copy_local.py --sets val
Then:                 python evaluation/evaluate.py --model .../weights/best.pt
Final models only:    add --sets test_in test_india to both commands.
"""
import argparse
import csv
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="weights file, e.g. best.pt")
    p.add_argument("--sets", nargs="+", default=["val"])
    p.add_argument("--name", help="result name (default: run folder name)")
    args = p.parse_args()

    from ultralytics import YOLO

    model_path = Path(args.model).resolve()
    name = args.name or (model_path.parent.parent.name
                         if model_path.parent.name == "weights" else model_path.stem)
    local = Path(CONFIG["local_dir"])
    out = Path(CONFIG["runs_dir"]) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    classes = CONFIG["classes"]
    held = f"test_{CONFIG['split']['held_out'].lower()}"

    rows, means = [], {}
    for s in args.sets:
        images = local / f"{s}.txt"
        if not images.exists():
            raise SystemExit(f"{images} not found: run copy_local.py --sets {s}")
        data = local / f"eval_{s}.yaml"
        data.write_text(yaml.safe_dump(
            {"train": str(images), "val": str(images), "names": dict(enumerate(classes))}))
        box = YOLO(args.model).val(data=str(data), split="val", project=str(out),
                                   name=f"{name}_{s}", exist_ok=True,
                                   **CONFIG["evaluation"]).box
        for i, c in enumerate(box.ap_class_index):
            rows.append([s, classes[int(c)], float(box.ap50[i]), float(box.ap[i])])
        means[s] = (float(box.map50), float(box.map))
        rows.append([s, "all", *means[s]])

    if "test_in" in means and held in means:
        gap = [a - b for a, b in zip(means["test_in"], means[held])]
        rows.append([f"gap (test_in - {held})", "all", *gap])

    print(f"\n{'set':34}{'class':>6}{'mAP50':>9}{'mAP50-95':>10}")
    for s, c, ap50, ap in rows:
        print(f"{s:34}{c:>6}{ap50:>9.4f}{ap:>10.4f}")

    result = out / f"{name}_{'_'.join(args.sets)}.csv"
    with open(result, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "class", "mAP50", "mAP50-95"])
        writer.writerows(rows)
    print(f"saved {result}")


if __name__ == "__main__":
    main()
