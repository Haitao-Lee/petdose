"""Evaluate paired dose maps on their original image grid."""
import argparse
import json
import math
from pathlib import Path
import nibabel as nib
import numpy as np

def endpoints(values, voxel_cc):
    percentiles = np.quantile(values, [0.1, 0.05, 0.02, 0.5], method="linear")
    hottest = []
    for cc in (2.0, 0.1):
        count = math.ceil(np.nextafter(cc / voxel_cc, -np.inf))
        index = max(len(values)-count, 0)
        hottest.append(np.partition(values, index)[index])
    return np.r_[percentiles, values.mean(dtype=float), hottest]

def calculate(reference, prediction, voxel_cc, global_max):
    peak = float(reference.max())
    if peak <= 0 or global_max <= 0 or voxel_cc <= 0:
        raise ValueError("Positive reference peak, global maximum and voxel volume required.")
    error = np.abs(prediction.astype(float)-reference)
    result = {}
    for name, mask in (("MARE50", reference > .5*peak), ("MARE2", reference > .02*peak),
                       ("MAREg", reference > .001*global_max)):
        result[name] = float(100*np.mean(error[mask]/reference[mask])) if mask.any() else None
    result["MAE"] = float(error.mean())
    result["PDR"] = float(prediction.max()/peak)
    result["PLE"] = math.dist(np.unravel_index(reference.argmax(), reference.shape),
                              np.unravel_index(prediction.argmax(), prediction.shape))
    roi = reference > .02*peak
    delta = np.abs(endpoints(prediction[roi], voxel_cc)-endpoints(reference[roi], voxel_cc))*100/peak
    result.update(zip(("D90", "D95", "D98", "D50", "Dmean", "D2cc", "D0.1cc"), map(float, delta)))
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--prediction", type=Path, required=True)
    p.add_argument("--global-max", type=float, required=True)
    a = p.parse_args()
    ref, pred = nib.load(a.reference), nib.load(a.prediction)
    if ref.shape != pred.shape or not np.allclose(ref.affine, pred.affine, atol=1e-4):
        p.error("Reference and prediction must share the same grid.")
    voxel_cc = abs(np.linalg.det(ref.affine[:3,:3]))/1000
    r, q = ref.get_fdata(dtype=np.float32), pred.get_fdata(dtype=np.float32)
    if not np.isfinite(r).all() or not np.isfinite(q).all():
        p.error("Dose maps must contain finite values.")
    print(json.dumps(calculate(r, q, voxel_cc, a.global_max), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
