#!/usr/bin/env python3
"""Create reproducible sample-level nnU-Net folds from imagesTr filenames."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Dataset001_DosePred raw dataset folder")
    parser.add_argument("--out", type=Path, required=True, help="Destination splits_final.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = args.raw.expanduser().resolve() / "imagesTr"
    cases = sorted(p.name.removesuffix("_0000.nii.gz") for p in image_dir.glob("*_0000.nii.gz"))
    if len(cases) < args.folds or args.folds < 2:
        parser.error(f"Need at least {args.folds} samples and at least two folds; found {len(cases)}.")
    shuffled = cases.copy()
    random.Random(args.seed).shuffle(shuffled)
    fold_sizes = [len(cases) // args.folds + (i < len(cases) % args.folds) for i in range(args.folds)]
    folds = []
    start = 0
    for size in fold_sizes:
        val = sorted(shuffled[start:start + size])
        val_set = set(val)
        train = sorted(case for case in cases if case not in val_set)
        folds.append({"train": train, "val": val})
        start += size

    destination = args.out.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.folds} sample-level folds ({len(cases)} samples), seed={args.seed}: {destination}")
    print("This script does not group samples by patient.")


if __name__ == "__main__":
    main()
