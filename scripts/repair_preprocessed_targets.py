#!/usr/bin/env python3
"""Restore continuous float dose targets after nnU-Net's segmentation preprocessing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import blosc2
import numpy as np
import SimpleITK as sitk
from skimage.transform import resize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Dataset001_DosePred raw dataset folder")
    parser.add_argument("--preprocessed", type=Path, required=True, help="nnUNetPlans_3d_fullres folder")
    parser.add_argument("--apply", action="store_true", help="Replace the preprocessed *_seg.b2nd targets")
    args = parser.parse_args()
    raw = args.raw.expanduser().resolve()
    pre = args.preprocessed.expanduser().resolve()
    plans_path = pre.parent / "nnUNetPlans.json"
    if not plans_path.is_file():
        parser.error(f"Missing plans file: {plans_path}")

    transpose = json.loads(plans_path.read_text(encoding="utf-8"))["transpose_forward"]
    if sorted(transpose) != list(range(3)):
        parser.error(f"Expected a 3-D transpose permutation, got {transpose}")

    files = sorted((raw / "imagesTr").glob("*_0000.nii.gz"))
    if not files:
        parser.error(f"No CT image files found under {raw / 'imagesTr'}")
    issues: list[str] = []
    prepared: list[tuple[Path, np.ndarray]] = []
    for image_path in files:
        case_id = image_path.name.removesuffix("_0000.nii.gz")
        image_cache = pre / f"{case_id}.b2nd"
        seg_cache = pre / f"{case_id}_seg.b2nd"
        label_path = raw / "labelsTr" / f"{case_id}.nii.gz"
        if not image_cache.is_file() or not seg_cache.is_file() or not label_path.is_file():
            issues.append(f"{case_id}: missing preprocessed image, target, or raw label")
            continue
        data_shape = tuple(blosc2.open(str(image_cache)).shape[1:])
        original_shape = tuple(data_shape[i] for i in np.argsort(transpose))
        image = sitk.ReadImage(str(label_path))
        dose = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
        if dose.shape != original_shape:
            dose = resize(dose, original_shape, order=1, mode="edge", clip=True, anti_aliasing=False)
        target = dose[None].transpose([0, *(int(axis) + 1 for axis in transpose)])
        target = np.ascontiguousarray(np.clip(target, 0.0, None), dtype=np.float32)
        if tuple(target.shape[1:]) != data_shape:
            issues.append(f"{case_id}: target shape {target.shape[1:]} != image shape {data_shape}")
            continue
        prepared.append((seg_cache, target))

    if issues:
        raise RuntimeError("Preprocessing target repair stopped:\n" + "\n".join(issues[:20]))
    print(f"Validated {len(prepared)} continuous targets.")
    if not args.apply:
        print("Dry run only. Re-run with --apply to replace the segmentation-style cached targets.")
        return

    for path, target in prepared:
        temporary = path.with_name(path.stem + ".tmp.b2nd")
        if temporary.exists():
            raise FileExistsError(f"Temporary output already exists: {temporary}")
        try:
            blosc2.asarray(target, urlpath=str(temporary))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Replaced {len(prepared)} cached targets with float32 continuous dose values.")


if __name__ == "__main__":
    main()
