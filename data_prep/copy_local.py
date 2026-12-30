"""Copy the train and val images and labels to local disk for faster training.

Run after make_splits.py. Writes <out>/train.txt, val.txt and data_in.yaml.
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())


def copy_one(job):
    image, folder = job
    label = image.parent.parent / "labels" / f"{image.stem}.txt"
    new_image = folder / "images" / image.name
    new_label = folder / "labels" / label.name
    if not new_label.exists():  # the label is copied last, so the pair is complete
        shutil.copyfile(image, new_image)
        shutil.copyfile(label, new_label)
    return str(new_image)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", default=CONFIG["splits_dir"])
    p.add_argument("--out", default=CONFIG["local_dir"])
    p.add_argument("--threads", type=int, default=CONFIG["io_threads"])
    p.add_argument("--sets", nargs="+", default=["train", "val"])
    args = p.parse_args()
    splits, out = Path(args.splits), Path(args.out).resolve()
    data = yaml.safe_load((splits / CONFIG["data_yaml"]).read_text())

    for split in args.sets:
        folder = out / split  # one folder per split, so each gets its own label cache
        for sub in ("images", "labels"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        images = (splits / f"{split}.txt").read_text().splitlines()
        jobs = [(Path(line), folder) for line in images if line.strip()]
        with ThreadPoolExecutor(args.threads) as pool:
            copied = list(pool.map(copy_one, jobs))
        (out / f"{split}.txt").write_text("\n".join(copied) + "\n")
        data[split] = str(out / f"{split}.txt")
        print(f"{split}: {len(copied)} images copied to {folder}")

    if "train" not in args.sets:
        return
    data.pop("test", None)  # test sets are not copied
    (out / CONFIG["data_yaml"]).write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"train with: --data {out / 'data_in.yaml'}")


if __name__ == "__main__":
    main()
