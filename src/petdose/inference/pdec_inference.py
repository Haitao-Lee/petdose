"""Apply Progressive Dose Error Calibration (PDEC) on the archived label scale."""

import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np

from cert_spatial_postprocess import FrozenForest


PROJECT_ROOT = Path(os.environ.get("PETDOSE_ROOT", Path(__file__).resolve().parents[3])).expanduser().resolve()
os.environ.setdefault("nnUNet_raw", str(PROJECT_ROOT / "nnUNet_raw"))
os.environ.setdefault("nnUNet_preprocessed", str(PROJECT_ROOT / "nnUNet_preprocessed"))
os.environ.setdefault("nnUNet_results", str(PROJECT_ROOT / "nnUNet_results"))
MODEL = PROJECT_ROOT / "models" / "pdec" / "pdec_regional.npz"
CHECKPOINT_SHA = "f52565790c2364aca7e288793c62f92810c32925c5cddc132a3dbd3b6e030e70"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_checkpoint(path):
    if digest(path) != CHECKPOINT_SHA:
        raise ValueError("PDEC requires the original BHWL + AGPM Fold 0 checkpoint (legacy nnU-Net trainer ID).")


def load_model(path=MODEL, *, full=False):
    import pdec_calibration_core as core

    path = Path(path)
    if digest(path) != path.with_suffix(".sha256").read_text("ascii").strip():
        raise ValueError("PDEC regional calibration failed the checksum check.")
    with np.load(path, allow_pickle=False) as state:
        if str(state["source_sha"]) != digest(core.__file__):
            raise ValueError("PDEC calibration code and weights differ.")
        if not np.array_equal(state["pairs"], core.PAIRS):
            raise ValueError("Feature order differs from the calibrated model.")
        model = dict(pairs=state["pairs"], columns=state["columns"], cutoff=float(state["cutoff"]),
                    policy=tuple(state["policy"].tolist()), hot=FrozenForest(state),
                    tables=[dict(mean=float(m), grids=g) for m, g in zip(state["means"],state["grids"],strict=True)])
    if full:
        import pdec_low_dose_calibration as calibration

        table = path.with_name("pdec_full.npz")
        if digest(table) != table.with_suffix(".sha256").read_text("ascii").strip():
            raise ValueError("Risk calibration table failed the checksum check.")
        with np.load(table,allow_pickle=False) as weights:
            if str(weights["base_sha"]) != digest(path) or str(weights["source_sha"]) != digest(calibration.__file__):
                raise ValueError("Risk calibration requires matching frozen weights and code.")
            model["risk_table"] = weights["full"]
    return model


def resize_original(field, shape):
    from skimage.transform import resize

    return np.ascontiguousarray(resize(field.transpose(1,0,2),shape,order=1,mode="edge",
                                       clip=True,anti_aliasing=False),dtype=np.float32)


def original_gate(predictor, data, shape):
    """Aggregate the actual AGPM gate with the archived mirror and window weighting."""
    import torch

    class GateOnly(torch.nn.Module):
        def __init__(self, gate):
            super().__init__()
            self.gate = gate

        def forward(self, x):
            return self.gate(x[:,:1], x[:,1:2])

    network = predictor.network
    if tuple(predictor.plans_manager.transpose_backward) != (1,0,2):
        raise ValueError("Unexpected AGPM axis order.")
    try:
        predictor.network = GateOnly(network.gate).eval()
        with torch.inference_mode():
            field = predictor.predict_sliding_window_return_logits(torch.from_numpy(data))[0]
        return resize_original(field.float().cpu().numpy(), shape)
    finally:
        predictor.network = network


def from_images(ct, pet, shape):
    """Run the frozen base model with the nnU-Net image preprocessor."""
    import evaluate_pdec as base
    import torch

    results_root = Path(os.environ["nnUNet_results"])
    folder = results_root / "Dataset001_DosePred/nnUNetTrainerDoseRegionPlainAGUA3__nnUNetPlans__3d_fullres"
    check_checkpoint(folder / "fold_0/checkpoint_best.pth")
    predictor = base.nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=True,
                                    perform_everything_on_device=True, device=torch.device("cuda"), verbose=False)
    predictor.initialize_from_trained_model_folder(str(folder), use_folds=(0,), checkpoint_name="checkpoint_best.pth")
    data, _, _ = base.DefaultPreprocessor(verbose=False).run_case(
        [str(ct), str(pet)], None, predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json)
    with torch.inference_mode():
        pred = predictor.predict_sliding_window_return_logits(torch.from_numpy(data))[1].float().cpu().numpy()
    raw = resize_original(base.peak_first(pred), shape) * np.float32(base.GLOBAL_MAX)
    return raw, original_gate(predictor, data, shape)


def aligned(path, grid):
    image = nib.load(path)
    if image.shape != grid.shape or not np.allclose(image.affine,grid.affine,rtol=0,atol=1e-4):
        raise ValueError(f"Grid mismatch for {path}")
    return np.ascontiguousarray(image.get_fdata(dtype=np.float32).transpose(2,1,0))


def predict_dose(raw, pet, hu, spacing, gate, model):
    import pdec_calibration_core as core

    if "risk_table" not in model:
        return core.predict(raw,pet,hu,spacing,gate,model)
        import pdec_low_dose_calibration as low_dose

    x,prior,hot,h = core.inputs(raw,pet,hu,spacing)
    h = core.insert_gate(x,hot,h,gate)
    fields = core.fields(x,prior,hot,h,model)
    cutoff = model["cutoff"]
    initial = core.combine(raw,hot,fields,cutoff,model["policy"])
    prepared = low_dose.design(raw,initial,fields[0]*core.UNIT,fields[1]*core.UNIT,x[8],cutoff)
    return low_dose.apply(prepared,model["risk_table"])


def apply_nifti(base_dose, pet, ct, gate, out, model):

    out = Path(out)
    if out.resolve() in {Path(p).resolve() for p in (base_dose,pet,ct,gate) if isinstance(p,(str,Path))}:
        raise ValueError("Output would overwrite an input.")
    if (cert is None) != (gate is None):
        raise ValueError("Supply both the initial dose prediction and its matching AGPM gate.")
    grid = nib.load(base_dose if base_dose is not None else ct)
    spacing = np.asarray(grid.header.get_zooms()[::-1], dtype=float)
    if len(grid.shape) != 3 or not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Expected a valid 3-D grid.")
    pet_array, hu = aligned(pet,grid), aligned(ct,grid)
    if base_dose is None:
        raw, gate = from_images(ct,pet,hu.shape)
    else:
        raw = aligned(base_dose,grid)
        if isinstance(gate,(str,Path)):
            gate = np.load(gate,allow_pickle=False) if Path(gate).suffix == ".npy" else aligned(gate,grid)
    gate = np.asarray(gate,dtype=np.float32)
    if gate.shape != raw.shape or not all(np.isfinite(a).all() for a in (raw,gate,hu,pet_array)):
        raise ValueError("Invalid image values or gate dimensions.")
    if gate.min() < -1.01 or gate.max() > 1.01:
        raise ValueError("Expected the bounded AGPM gate before modulation.")
    result = predict_dose(raw,pet_array,hu,spacing,gate,model)
    if result.shape != raw.shape or not np.isfinite(result).all() or result.min() < 0:
        raise ValueError("Invalid PDEC dose prediction.")
    image = nib.Nifti1Image(result.transpose(2,1,0),grid.affine,grid.header.copy())
    image.set_data_dtype(np.float32)
    image.header.set_slope_inter(1.,0.)
    out.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=out.parent,suffix=".nii.gz",delete=False) as f:
        tmp = Path(f.name)
    try:
        nib.save(image,tmp)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pet",type=Path,required=True)
    p.add_argument("--ct",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True,help="Output .nii.gz on the fixed-simulation label scale")
    p.add_argument("--base-dose", "--cert-gy", dest="base_dose", type=Path,
                   help="Initial network dose before PDEC (legacy alias: --cert-gy)")
    p.add_argument("--gate",type=Path,help="Matched unscaled AGPM gate, aligned NIfTI or original ZYX .npy")
    p.add_argument("--pdec-full", "--cert-progressive-risk", dest="pdec_full", action="store_true",
                   help="Apply full PDEC, including low-dose calibration (legacy alias: --cert-progressive-risk)")
    args = p.parse_args()
    if not args.out.name.endswith(".nii.gz"):
        p.error("--out requires a .nii.gz destination")
    if args.base_dose is not None:
        checkpoint = (
            Path(os.environ["nnUNet_results"])
            / "Dataset001_DosePred"
            / "nnUNetTrainerDoseRegionPlainAGUA3__nnUNetPlans__3d_fullres"
            / "fold_0"
            / "checkpoint_best.pth"
        )
        check_checkpoint(checkpoint)
    apply_nifti(args.base_dose,args.pet,args.ct,args.gate,args.out,load_model(full=args.pdec_full))
