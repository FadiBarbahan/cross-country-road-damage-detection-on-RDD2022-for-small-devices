"""Block-wise split of RDD2022 (YOLO format) with one country held out.

Pools the labeled train and val folders, writes image path lists and two
data.yaml files. No images are copied.
"""
import argparse
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())
COUNTRIES = CONFIG["countries"]
CLASSES = CONFIG["classes"]
SETS = ["train", "val", "test_in"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    cfg = CONFIG["split"]
    p.add_argument("--data", default=CONFIG["data_root"], help="dataset root folder")
    p.add_argument("--out", default=CONFIG["splits_dir"])
    p.add_argument("--held-out", default=cfg["held_out"], choices=COUNTRIES)
    p.add_argument("--block-size", type=int, default=cfg["block_size"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    p.add_argument("--ratios", type=float, nargs=3, default=cfg["ratios"],
                   metavar=("TRAIN", "VAL", "TEST"))
    args = p.parse_args()
    if args.block_size < 1:
        p.error("--block-size must be at least 1")
    if abs(sum(args.ratios) - 1) > 1e-6:
        p.error("--ratios must add up to 1")
    return args


def collect(data):
    """Return {country: [(file_number, image_path), ...]}."""
    images = defaultdict(list)
    for folder in CONFIG["source_folders"]:
        img_dir = os.path.join(os.path.abspath(data), folder, "images")
        for name in os.listdir(img_dir):
            country, number = os.path.splitext(name)[0].rsplit("_", 1)
            if country in COUNTRIES:
                images[country].append((int(number), os.path.join(img_dir, name)))
    missing = [c for c in COUNTRIES if not images[c]]
    if missing:
        raise SystemExit(f"No images found for: {missing}")
    return images


def split_country(items, block_size, ratios, rng):
    """Shuffle blocks of consecutive file numbers and fill train, val, test."""
    blocks = defaultdict(list)
    for number, path in sorted(items):
        blocks[number // block_size].append(path)
    keys = sorted(blocks)
    rng.shuffle(keys)

    result = {s: [] for s in SETS}
    done = 0
    train_end = ratios[0] * len(items)
    val_end = (ratios[0] + ratios[1]) * len(items)
    for key in keys:
        middle = done + len(blocks[key]) / 2  # where the block's center falls
        target = "train" if middle < train_end else "val" if middle < val_end else "test_in"
        result[target] += blocks[key]
        done += len(blocks[key])
    return result


def box_classes(image_path):
    head, name = os.path.split(image_path)
    label = os.path.join(os.path.dirname(head), "labels", os.path.splitext(name)[0] + ".txt")
    with open(label) as f:
        return [int(line.split()[0]) for line in f if line.strip()]


def main():
    args = parse_args()
    images = collect(args.data)

    splits = {s: [] for s in SETS}
    for country in COUNTRIES:
        if country == args.held_out:
            continue
        rng = random.Random(f"{args.seed}-{country}")
        for s, paths in split_country(images[country], args.block_size, args.ratios, rng).items():
            splits[s] += paths
    held_name = f"test_{args.held_out.lower()}"
    splits[held_name] = [path for _, path in sorted(images[args.held_out])]

    empty_sets = [s for s, paths in splits.items() if not paths]
    if empty_sets:
        raise SystemExit(f"Empty sets {empty_sets}: use a smaller --block-size")

    os.makedirs(args.out, exist_ok=True)
    out = os.path.abspath(args.out)
    for s, paths in splits.items():
        with open(os.path.join(out, f"{s}.txt"), "w") as f:
            f.write("\n".join(sorted(paths)) + "\n")

    names = ", ".join(f"{i}: {c}" for i, c in enumerate(CLASSES))
    for yaml_name, test_set in ((Path(CONFIG["data_yaml"]).stem, "test_in"), (f"data_{args.held_out.lower()}", held_name)):
        with open(os.path.join(out, f"{yaml_name}.yaml"), "w") as f:
            f.write(f"train: {out}/train.txt\nval: {out}/val.txt\n"
                    f"test: {out}/{test_set}.txt\nnames: {{{names}}}\n")

    print(f"held out: {args.held_out} | block size: {args.block_size} | seed: {args.seed}")
    count = CONFIG["split"]["count_boxes"]
    header = "".join(f"{c:>7}" for c in CLASSES) if count else ""
    print(f"{'set':22}{'images':>8}{header}")
    with ThreadPoolExecutor(CONFIG["io_threads"]) as pool:
        for s, paths in splits.items():
            row = f"{s:22}{len(paths):>8}"
            if count:
                boxes = Counter(k for classes in pool.map(box_classes, paths) for k in classes)
                row += "".join(f"{boxes[i]:>7}" for i in range(len(CLASSES)))
            print(row)
    print(f"files written to {out}")


if __name__ == "__main__":
    main()
