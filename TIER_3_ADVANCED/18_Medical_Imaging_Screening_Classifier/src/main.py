"""Entry point for the medical imaging screening project.

Stages are separate so each can be run, inspected and re-run on its own:

    python src/main.py fetch      # download and verify the public dataset
    python src/main.py split      # build the patient-grouped stratified split
    python src/main.py train      # train (resumable, wall-clock budgeted)
    python src/main.py evaluate   # held-out metrics and figures
    python src/main.py all        # the four stages in order

Research and education only. This is not a diagnostic device and must not be
used for clinical decisions.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate  # noqa: E402
import fetch_data  # noqa: E402
import splits  # noqa: E402
import train  # noqa: E402

DEFAULT_DATA_ROOT = "data/input/chest_xray"
DEFAULT_SPLITS = "data/output/splits.json"
DEFAULT_RUN_DIR = "data/output/run"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="download and verify the dataset")
    fetch.add_argument("--dest", default="data/input")
    fetch.add_argument("--force", action="store_true")
    fetch.add_argument("--inspect", action="store_true")
    fetch.add_argument("--report", default=None)

    split = subparsers.add_parser("split", help="build the grouped stratified split")
    split.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    split.add_argument("--out", default=DEFAULT_SPLITS)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--ratios", default="0.70,0.15,0.15")

    trainer = subparsers.add_parser("train", help="train the classifier")
    trainer.add_argument("--splits", default=DEFAULT_SPLITS)
    trainer.add_argument("--data-root", default=None)
    trainer.add_argument("--out-dir", default=DEFAULT_RUN_DIR)
    trainer.add_argument("--epochs", type=int, default=4)
    trainer.add_argument("--image-size", type=int, default=160)
    trainer.add_argument("--batch-size", type=int, default=16)
    trainer.add_argument("--lr", type=float, default=3e-4)
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--threads", type=int, default=1)
    trainer.add_argument("--max-seconds", type=float, default=0)
    trainer.add_argument("--restart", action="store_true")

    evaluator = subparsers.add_parser("evaluate", help="held-out evaluation and figures")
    evaluator.add_argument("--splits", default=DEFAULT_SPLITS)
    evaluator.add_argument("--model", default=os.path.join(DEFAULT_RUN_DIR, "model.pt"))
    evaluator.add_argument("--data-root", default=None)
    evaluator.add_argument("--out-dir", default="docs/results")
    evaluator.add_argument("--batch-size", type=int, default=16)

    all_stages = subparsers.add_parser("all", help="run every stage in order")
    all_stages.add_argument("--dest", default="data/input")
    all_stages.add_argument("--epochs", type=int, default=4)
    all_stages.add_argument("--image-size", type=int, default=160)
    all_stages.add_argument("--max-seconds", type=float, default=0)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "fetch":
        return fetch_data.main(["--dest", args.dest] + (["--force"] if args.force else [])
                               + (["--inspect"] if args.inspect else [])
                               + (["--report", args.report] if args.report else []))
    if args.command == "split":
        return splits.main(["--data-root", args.data_root, "--out", args.out,
                            "--seed", str(args.seed), "--ratios", args.ratios])
    if args.command == "train":
        return train.main(["--splits", args.splits, "--out-dir", args.out_dir, "--epochs", str(args.epochs),
                           "--image-size", str(args.image_size), "--batch-size", str(args.batch_size),
                           "--lr", str(args.lr), "--seed", str(args.seed), "--threads", str(args.threads),
                           "--max-seconds", str(args.max_seconds)] + (["--restart"] if args.restart else []))
    if args.command == "evaluate":
        return evaluate.main(["--splits", args.splits, "--model", args.model, "--out-dir", args.out_dir,
                              "--batch-size", str(args.batch_size)])
    if args.command == "all":
        code = fetch_data.main(["--dest", args.dest])
        if code:
            return code
        code = splits.main(["--data-root", os.path.join(args.dest, "chest_xray"), "--out", DEFAULT_SPLITS])
        if code:
            return code
        code = train.main(["--splits", DEFAULT_SPLITS, "--out-dir", DEFAULT_RUN_DIR, "--epochs", str(args.epochs),
                           "--image-size", str(args.image_size), "--max-seconds", str(args.max_seconds)])
        if code not in (0, 3):
            return code
        if code == 3:
            print("training incomplete; re-run `python src/main.py train` to continue")
            return code
        return evaluate.main(["--splits", DEFAULT_SPLITS, "--model", os.path.join(DEFAULT_RUN_DIR, "model.pt")])
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
