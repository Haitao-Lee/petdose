#!/usr/bin/env python3
"""Install the PETDose trainer modules into the active nnU-Net v2 environment."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


TRAINERS = (
    "nnUNetTrainerDoseRegression.py",
    "nnUNetTrainerDoseBHWL.py",
    "nnUNetTrainerDoseAGUA.py",
    "nnUNetTrainerDoseAGPM.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Replace conflicting trainer modules in site-packages")
    args = parser.parse_args()
    try:
        import nnunetv2
    except ImportError as exc:
        raise SystemExit("Install nnU-Net v2 in the active Python environment first.") from exc

    source_dir = Path(__file__).resolve().parents[1] / "src" / "petdose" / "trainers"
    package_dir = Path(nnunetv2.__file__).resolve().parent / "training" / "nnUNetTrainer"
    missing = [name for name in TRAINERS if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing release trainer files: {missing}")
    package_dir.mkdir(parents=True, exist_ok=True)
    for name in TRAINERS:
        source, destination = source_dir / name, package_dir / name
        if destination.exists() and destination.read_bytes() != source.read_bytes() and not args.overwrite:
            raise FileExistsError(f"{destination} differs; back it up and rerun with --overwrite.")
        if not destination.exists() or destination.read_bytes() != source.read_bytes():
            shutil.copy2(source, destination)
        print(f"Installed {name} -> {destination}")


if __name__ == "__main__":
    main()
