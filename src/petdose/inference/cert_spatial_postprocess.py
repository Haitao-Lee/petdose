"""Peak-preserving spatial residual utilities for fixed-simulation dose labels."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
from scipy.ndimage import uniform_filter


DEFAULT_STRENGTH = 0.80
ACTIVE = .001
MODEL_SHA256 = '8dc5043ce2a70d0b851caa58269f31b8b03e9b8eab41287e0f677b921eb8ac1a'
MODEL_FILE = Path(__file__).resolve().parent / 'cert_calibration' / 'spatial_model.npz'


def load_frozen_model(path=MODEL_FILE):
    path = Path(path)
    with path.open('rb') as handle:
        checksum = hashlib.file_digest(handle, 'sha256').hexdigest()
    if checksum != MODEL_SHA256:
        raise ValueError(f'Frozen CERT spatial model differs from the validated artifact: {path}')
    with np.load(path, allow_pickle=False) as state:
        return FrozenForest(state)


class FrozenForest:
    """Run the frozen numerical boosted trees without a sklearn version dependency."""

    def __init__(self, state):
        self.base = float(state['base'][0])
        values, features, thresholds = state['value'], state['feature'], state['threshold']
        left, right, leaf, offsets = state['left'], state['right'], state['leaf'], state['offsets']
        self.trees = []
        for start, stop in zip(offsets[:-1], offsets[1:]):
            self.trees.append(tuple(
                (float(values[i]), int(features[i]), float(thresholds[i]), int(left[i]),
                 int(right[i]), bool(leaf[i])) for i in range(int(start), int(stop))
            ))

    def predict(self, features):
        output = np.full(len(features), self.base, dtype=np.float64)
        rows = np.arange(len(features), dtype=np.intp)
        for tree in self.trees:
            pending = [(0, rows)]
            while pending:
                node, indices = pending.pop()
                value, feature, threshold, left, right, leaf = tree[node]
                if leaf:
                    output[indices] += value
                else:
                    mask = features[indices, feature].astype(np.float64) <= threshold
                    if np.any(mask):
                        pending.append((left, indices[mask]))
                    if not np.all(mask):
                        pending.append((right, indices[~mask]))
        return output


def restore_low_dose(original, corrected, local_pet, pet_scale):
    """Partly undo negative corrections in cold voxels supported by local PET."""
    peak = original.max()
    indices = np.flatnonzero(
        (corrected < original) & (original >= ACTIVE * peak) & (original < .14 * peak)
    )
    fraction = original[indices] / peak
    dose_ramp = np.clip((fraction - .008) / (.14 - .008), 0., 1.)
    dose_ramp = dose_ramp * dose_ramp * (3 - 2 * dose_ramp)
    low_strength = np.full(len(indices), .15)
    strength = low_strength + (.8 - low_strength) * dose_ramp
    restoration = (original[indices] - corrected[indices]) * (1 - strength / .8)
    pet_signal = local_pet[indices] / pet_scale
    pet_ramp = np.clip((pet_signal - .02) / (.12 - .02), 0., 1.)
    gate = pet_ramp * pet_ramp * (3 - 2 * pet_ramp)
    corrected[indices] += restoration * gate


def correct_cert_dose(dose, pet, spacing, global_max, model, strength=DEFAULT_STRENGTH, *, pet_gate=False):
    """Correct a fixed-simulation Gy image given aligned PET; arrays use z, y, x order."""
    dose = np.ascontiguousarray(dose)
    pet = np.ascontiguousarray(pet, dtype=np.float32)
    spacing = np.asarray(spacing)
    if (dose.ndim != 3 or dose.shape != pet.shape or dose.size == 0
            or not np.issubdtype(dose.dtype, np.floating)
            or not np.isfinite(dose).all() or not np.isfinite(pet).all()):
        raise ValueError('Dose and PET must be finite, aligned, nonempty 3-D images with floating-point dose')
    if (spacing.shape != (3,) or not np.isfinite(spacing).all() or min(spacing) <= 0
            or not math.isfinite(global_max) or global_max <= 0):
        raise ValueError('Spacing and global maximum must be positive and finite')
    if not 0. <= strength <= 1.:
        raise ValueError('Spatial strength must be between zero and one')
    if pet_gate and strength != DEFAULT_STRENGTH:
        raise ValueError('The locked PET gate applies to the 80 percent spatial base')
    peak = dose.max()
    if peak <= 0:
        raise ValueError('CERT prediction must have a positive dose peak')
    corrected = dose.copy()
    if strength == 0.:
        return corrected

    flat = dose.ravel()
    pet_flat = pet.ravel()
    selected = np.flatnonzero(flat >= peak * ACTIVE)
    pet_scale = max(float(np.quantile(pet_flat[selected], .995)), 1e-6)
    voxel_cc = math.prod(map(float, spacing)) / 1000
    hot_count = max(1, min(flat.size, math.ceil(math.nextafter(2. / voxel_cc, -math.inf))))
    hot_rank = flat.size - hot_count
    d2cc_over_peak = np.partition(flat, hot_rank)[hot_rank] / peak
    half_volume = float(np.count_nonzero(flat >= .5 * peak)) * voxel_cc
    local_dose = uniform_filter(dose, size=3, mode='nearest').ravel()
    local_pet = uniform_filter(pet, size=3, mode='nearest').ravel()
    peak_coordinate = np.array(np.unravel_index(dose.argmax(), dose.shape), dtype=np.float32)
    spacing32 = spacing.astype(np.float32)
    ceiling = np.nextafter(peak, np.zeros_like(peak))
    out = corrected.ravel()

    for left in range(0, len(selected), 100000):
        idx = selected[left:left + 100000]
        pred = flat[idx]
        features = np.empty((len(idx), 9), dtype=np.float32)
        features[:, 0] = pred / peak
        features[:, 1] = local_dose[idx] / peak
        features[:, 2] = np.clip(pet_flat[idx] / pet_scale, 0, 2)
        features[:, 3] = np.clip(local_pet[idx] / pet_scale, 0, 2)
        coords = np.asarray(np.unravel_index(idx, dose.shape), dtype=np.float32)
        distances = (coords - peak_coordinate[:, None]) * spacing32[:, None]
        features[:, 4] = np.sqrt(np.sum(np.square(distances), axis=0))
        features[:, 5:] = d2cc_over_peak, half_volume, peak / global_max, np.log1p(pet_scale)
        residual = model.predict(features)
        limit = np.minimum(.20, .6 * pred / peak)
        candidate = pred + strength * peak * np.clip(residual, -limit, limit)
        out[idx] = np.where(pred == peak, peak, np.clip(candidate, 0., ceiling))
    if pet_gate:
        restore_low_dose(flat, out, local_pet, pet_scale)
    return corrected


def correct_nifti(dose_path, pet_path, output_path, global_max, model, strength=DEFAULT_STRENGTH, *, pet_gate=False):
    """Run the stage on matched NIfTI inputs and write atomically on the dose grid."""
    dose_path, pet_path, output_path = map(Path, (dose_path, pet_path, output_path))
    if output_path.resolve() in {dose_path.resolve(), pet_path.resolve()}:
        raise ValueError('Use a different output file for spatial correction')
    dose_image, pet_image = map(nib.load, (dose_path, pet_path))
    if dose_image.shape != pet_image.shape or not np.allclose(
        dose_image.affine, pet_image.affine, atol=1e-4, rtol=0
    ):
        raise ValueError(f'CERT prediction and PET grids differ: {dose_path.name}')
    dose = np.asarray(dose_image.dataobj).transpose(2, 1, 0)
    pet = pet_image.get_fdata(dtype=np.float32).transpose(2, 1, 0)
    corrected = correct_cert_dose(
        dose, pet, dose_image.header.get_zooms()[::-1], global_max, model, strength, pet_gate=pet_gate
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image = nib.Nifti1Image(corrected.transpose(2, 1, 0), dose_image.affine, dose_image.header.copy())
    output_image.set_data_dtype(corrected.dtype)
    with NamedTemporaryFile(dir=output_path.parent, suffix='.nii.gz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        nib.save(output_image, temporary)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cert-dir', type=Path, required=True, help='Directory containing *_predict_gy.nii.gz')
    parser.add_argument('--pet-dir', type=Path, required=True, help='Directory containing *_0001.nii.gz')
    parser.add_argument('--normalization', type=Path, required=True, help='JSON with the training global_max')
    parser.add_argument('--out', type=Path, required=True, help='Output directory for corrected fixed-scale predictions')
    parser.add_argument('--model', type=Path, default=MODEL_FILE)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--pet-gate', action='store_true',
                        help='apply the experimental locked low-dose PET gate')
    args = parser.parse_args()
    if args.out.resolve() in {args.cert_dir.resolve(), args.pet_dir.resolve()}:
        parser.error('--out must be separate from the CERT and PET directories')
    global_max = float(json.loads(args.normalization.read_text(encoding='utf-8-sig'))['global_max'])
    cases = args.cases or [p.name.removesuffix('_predict_gy.nii.gz')
                           for p in sorted(args.cert_dir.glob('*_predict_gy.nii.gz'))]
    if not cases:
        parser.error('no CERT predictions found')
    model = load_frozen_model(args.model)
    for i, case in enumerate(cases, 1):
        correct_nifti(args.cert_dir / f'{case}_predict_gy.nii.gz', args.pet_dir / f'{case}_0001.nii.gz',
                      args.out / f'{case}_predict_gy.nii.gz', global_max, model, pet_gate=args.pet_gate)
        print(f'{i}/{len(cases)} {case}', flush=True)


if __name__ == '__main__':
    main()
