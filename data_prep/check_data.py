import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import yaml

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "project.yaml").read_text())
DATA = sys.argv[1] if len(sys.argv) > 1 else CONFIG["data_root"]
expected = CONFIG["expected_images"]

def read(job):
    split, name = job
    stem = os.path.splitext(name)[0]
    country = stem.rsplit("_", 1)[0]
    path = f"{DATA}/{split}/labels/{stem}.txt"
    if not os.path.exists(path):
        return country, None
    with open(path) as f:
        return country, [int(line.split()[0]) for line in f if line.strip()]

jobs = [(s, n) for s in CONFIG["source_folders"] for n in os.listdir(f"{DATA}/{s}/images")]
images, empty, missing, boxes = Counter(), Counter(), Counter(), Counter()

with ThreadPoolExecutor(CONFIG["io_threads"]) as pool:
    for country, classes in pool.map(read, jobs):
        images[country] += 1
        if classes is None:
            missing[country] += 1
        elif not classes:
            empty[country] += 1
        else:
            boxes.update((country, c) for c in classes)

print(f"{'country':15}{'images':>8}{'expected':>10}{'empty':>7}{'missing':>9}"
      + "".join(f"{c:>7}" for c in CONFIG["classes"]))
for c, n in expected.items():
    print(f"{c:15}{images[c]:>8}{n:>10}{empty[c]:>7}{missing[c]:>9}"
          + "".join(f"{boxes[c, k]:>7}" for k in range(len(CONFIG["classes"]))))

print("duplicate names:", len(jobs) - len({n for _, n in jobs}))
print("class IDs found:", sorted({k for _, k in boxes}))