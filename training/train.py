"""Train a model with the shared recipe in configs/train.yaml, or resume a run.

New run:  python training/train.py --model yolov8n.yaml --name m0
Resume:   python training/train.py --resume /kaggle/working/runs/m0_seed0/weights/last.pt
A .yaml model starts from random weights; a .pt model starts from its weights.
"""
import argparse
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def main():
    project = yaml.safe_load((CONFIGS / "project.yaml").read_text())
    recipe = yaml.safe_load((CONFIGS / "train.yaml").read_text())
    default_data = Path(project["local_dir"]) / project["data_yaml"]

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="yolov8n.yaml, yolov8n.pt, or a custom model yaml")
    group.add_argument("--resume", help="last.pt of an interrupted run")
    p.add_argument("--name", help="run name, e.g. m0 (default: model file name)")
    p.add_argument("--data", default=str(default_data))
    p.add_argument("--epochs", type=int, help="override, for tests only")
    p.add_argument("--seed", type=int, help="override the recipe seed")
    args = p.parse_args()

    from ultralytics import YOLO

    if args.resume:  # the run's own settings are restored from the checkpoint
        import torch

        # A finished run has epoch -1; "resuming" it would start an unrelated training.
        if torch.load(args.resume, map_location="cpu", weights_only=False).get("epoch", -1) < 0:
            raise SystemExit("This run already finished, there is nothing to resume.")
        YOLO(args.resume).train(resume=True)
        return

    for key in ("epochs", "seed"):
        if getattr(args, key) is not None:
            recipe[key] = getattr(args, key)
    name = f"{args.name or Path(args.model).stem}_seed{recipe['seed']}"
    YOLO(args.model).train(data=args.data, project=project["runs_dir"], name=name, **recipe)


if __name__ == "__main__":
    main()
