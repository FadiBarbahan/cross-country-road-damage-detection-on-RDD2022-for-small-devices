import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys
DATA = sys.argv[1]   # dataset path given on the command line

expected = {"Japan": 10506, "India": 7706, "Czech": 2829, "United_States": 4805}

def read(job):
    split, name = job
    stem = os.path.splitext(name)[0]
    country = stem.rsplit("_", 1)[0]
    path = f"{DATA}/{split}/labels/{stem}.txt"
    if not os.path.exists(path):
        return country, None
    with open(path) as f:
        return country, [int(line.split()[0]) for line in f if line.strip()]

jobs = [(s, n) for s in ("train", "val") for n in os.listdir(f"{DATA}/{s}/images")]
images, empty, missing, boxes = Counter(), Counter(), Counter(), Counter()

with ThreadPoolExecutor(16) as pool:
    for country, classes in pool.map(read, jobs):
        images[country] += 1
        if classes is None:
            missing[country] += 1
        elif not classes:
            empty[country] += 1
        else:
            boxes.update((country, c) for c in classes)

print(f"{'country':15}{'images':>8}{'expected':>10}{'empty':>7}{'missing':>9}"
      f"{'D00':>7}{'D10':>7}{'D20':>7}{'D40':>7}")
for c, n in expected.items():
    print(f"{c:15}{images[c]:>8}{n:>10}{empty[c]:>7}{missing[c]:>9}"
          + "".join(f"{boxes[c, k]:>7}" for k in range(4)))

print("duplicate names:", len(jobs) - len({n for _, n in jobs}))
print("class IDs found:", sorted({k for _, k in boxes}))