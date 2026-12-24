"""Create a reproducible volume-level training, validation and test split."""
import argparse
import json
import random
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--test-list", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    cases = sorted(f.name.removesuffix("_0000.nii.gz") for f in (a.raw / "imagesTr").glob("*_0000.nii.gz"))
    if len(cases) < 10:
        p.error("At least ten volumes are required.")
    random.Random(a.seed).shuffle(cases)
    n_train, n_val = round(len(cases)*0.7), round(len(cases)*0.1)
    train, val, test = cases[:n_train], cases[n_train:n_train+n_val], cases[n_train+n_val:]
    a.splits.parent.mkdir(parents=True, exist_ok=True)
    a.test_list.parent.mkdir(parents=True, exist_ok=True)
    a.splits.write_text(json.dumps([{"train": sorted(train), "val": sorted(val)}], indent=2)+"\n", encoding="utf-8")
    a.test_list.write_text("\n".join(sorted(test))+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()
