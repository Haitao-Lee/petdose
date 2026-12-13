#!/usr/bin/env python3
"""Build an nnU-Net raw dataset from a CSV manifest without changing source files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk


CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
EPSILON = 1e-8


def read_manifest(path: Path) -> list[dict[str, Path | str]]:
    rows: list[dict[str, Path | str]] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"case_id", "ct", "pet", "dose"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Manifest columns must include: {', '.join(sorted(required))}")
        for line, row in enumerate(reader, start=2):
            case_id = (row.get("case_id") or "").strip()
            if not CASE_ID.fullmatch(case_id):
                raise ValueError(f"Invalid case_id on manifest line {line}: {case_id!r}")
            if case_id in seen:
                raise ValueError(f"Duplicate case_id on manifest line {line}: {case_id}")
            seen.add(case_id)
            record: dict[str, Path | str] = {"case_id": case_id}
            for key in ("ct", "pet", "dose"):
                value = (row.get(key) or "").strip()
                if not value:
                    raise ValueError(f"Missing {key} path on manifest line {line}")
                source = Path(value).expanduser()
                if not source.is_absolute():
                    source = path.parent / source
                source = source.resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"Manifest line {line}: {key} file not found: {source}")
                record[key] = source
            rows.append(record)
    if not rows:
        raise ValueError("The manifest contains no samples.")
    return rows


def same_grid(first: sitk.Image, other: sitk.Image, atol: float = 1e-4) -> bool:
    return (
        first.GetDimension() == other.GetDimension() == 3
        and first.GetSize() == other.GetSize()
        and np.allclose(first.GetSpacing(), other.GetSpacing(), rtol=0, atol=atol)
        and np.allclose(first.GetOrigin(), other.GetOrigin(), rtol=0, atol=atol)
        and np.allclose(first.GetDirection(), other.GetDirection(), rtol=0, atol=atol)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with case_id, ct, pet, and dose columns")
    parser.add_argument("--out", type=Path, required=True, help="New Dataset001_DosePred output directory")
    parser.add_argument(
        "--flip-dose-y",
        action="store_true",
        help="Reproduce the archived label transform: flip dose array axis Y and copy CT geometry.",
    )
    args = parser.parse_args()
    manifest = args.manifest.expanduser().resolve()
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory must be new or empty: {output}")

    records = read_manifest(manifest)
    global_max = 0.0
    for record in records:
        ct = sitk.ReadImage(str(record["ct"]))
        pet = sitk.ReadImage(str(record["pet"]))
        dose = sitk.ReadImage(str(record["dose"]))
        if ct.GetDimension() != 3 or not same_grid(ct, pet):
            raise ValueError(f"{record['case_id']}: CT and PET must share the same 3-D grid.")
        if dose.GetDimension() != 3 or dose.GetSize() != ct.GetSize():
            raise ValueError(f"{record['case_id']}: dose shape must match CT shape.")
        if not args.flip_dose_y and not same_grid(ct, dose):
            raise ValueError(
                f"{record['case_id']}: dose geometry differs from CT; verify alignment or explicitly use --flip-dose-y."
            )
        values = sitk.GetArrayViewFromImage(dose)
        if not np.isfinite(values).all() or float(values.min()) < 0:
            raise ValueError(f"{record['case_id']}: dose contains non-finite or negative values.")
        global_max = max(global_max, float(values.max()))
    if global_max <= 0:
        raise ValueError("All dose labels are zero.")

    images_dir, labels_dir = output / "imagesTr", output / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        case_id = str(record["case_id"])
        ct = sitk.ReadImage(str(record["ct"]))
        pet = sitk.ReadImage(str(record["pet"]))
        dose = sitk.ReadImage(str(record["dose"]))
        dose_array = sitk.GetArrayFromImage(dose).astype(np.float32, copy=False)
        if args.flip_dose_y:
            dose_array = np.flip(dose_array, axis=1).copy()
        normalized = (dose_array / (global_max + EPSILON)).astype(np.float32, copy=False)
        label = sitk.GetImageFromArray(normalized)
        label.CopyInformation(ct)
        sitk.WriteImage(ct, str(images_dir / f"{case_id}_0000.nii.gz"), useCompression=True)
        sitk.WriteImage(pet, str(images_dir / f"{case_id}_0001.nii.gz"), useCompression=True)
        sitk.WriteImage(label, str(labels_dir / f"{case_id}.nii.gz"), useCompression=True)

    dataset = {
        "name": "Dataset001_DosePred",
        "description": "CT and PET to continuous dose-distribution regression",
        "reference": "",
        "licence": "See the original data provider's terms",
        "tensorImageSize": "4D",
        "modality": {"0": "CT", "1": "PET"},
        "labels": {"background": 0, "dose": 1},
        "numTraining": len(records),
        "file_ending": ".nii.gz",
        "channel_names": {"0": "CT", "1": "PET"},
        "overwrite_image_reader_writer": "SimpleITKIO",
        "regression": True,
        "regression_settings": {
            "loss_function": "region-weighted MSE",
            "global_max": global_max,
            "unit": "Gy per fixed 1e8 simulated particles",
        },
        "task_type": "regression",
    }
    stats = {
        "normalization_method": "global_max",
        "global_max": global_max,
        "epsilon": EPSILON,
        "unit": "Gy per fixed 1e8 simulated particles",
        "description": "Training labels are divided by global_max + epsilon; this is not a clinical activity/time calibration.",
        "dose_y_flipped": bool(args.flip_dose_y),
        "sample_count": len(records),
    }
    (output / "dataset.json").write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    (output / "dose_normalization_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} samples at {output}")
    print(f"Fixed-simulation label global maximum: {global_max:.9g} Gy per 1e8 simulated particles")
    print(f"Dose Y-axis flip applied: {bool(args.flip_dose_y)}")


if __name__ == "__main__":
    main()
