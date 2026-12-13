"""Evaluate a trained model on labelled cases using the original image grid.

The exported dose values retain the fixed simulated-particle scale of the
training labels. They are not calibrated to a patient's administered activity
or time-integrated clinical dose.
"""
import argparse
import json
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from skimage.transform import resize

PROJECT_ROOT = Path(os.environ.get("PETDOSE_ROOT", Path(__file__).resolve().parents[3])).expanduser().resolve()
os.environ.setdefault("nnUNet_raw", str(PROJECT_ROOT / "nnUNet_raw"))
os.environ.setdefault("nnUNet_preprocessed", str(PROJECT_ROOT / "nnUNet_preprocessed"))
os.environ.setdefault("nnUNet_results", str(PROJECT_ROOT / "nnUNet_results"))

from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

ROOT = PROJECT_ROOT
RAW = Path(os.environ["nnUNet_raw"]) / "Dataset001_DosePred"
PRE = Path(os.environ["nnUNet_preprocessed"]) / "Dataset001_DosePred"
RESULTS_ROOT = Path(os.environ["nnUNet_results"])
RESULT = RESULTS_ROOT / "Dataset001_DosePred" / "nnUNetTrainerDoseRegression__nnUNetPlans__3d_fullres"
OUT = PROJECT_ROOT / "evaluation" / "fold0_prediction"

with open(RAW / 'dose_normalization_stats.json') as f:
    GLOBAL_MAX = float(json.load(f)['global_max'])
FG_THRESH = 0.001 * GLOBAL_MAX  # fixed-simulation label scale


def peak_first(pred_n):
    peak = float(pred_n.max()) + 1e-12
    weight = np.clip((pred_n / peak - 0.65) / 0.35, 0, 1) * (pred_n > 0.5 * peak)
    return (pred_n * (1 + (1.005 - 1) * weight)).astype(np.float32)


def compute_metrics(pred_gy, label_gy):
    from skimage.metrics import structural_similarity
    diff = np.abs(pred_gy - label_gy)
    mae = float(diff.mean())
    rmse = float(np.sqrt(((pred_gy - label_gy) ** 2).mean()))
    max_ae = float(diff.max())
    baseline_mae = float(np.abs(label_gy).mean())

    fg = label_gy > FG_THRESH
    n_fg = int(fg.sum())
    if n_fg > 0:
        fg_mae = float(diff[fg].mean())
        fg_rmse = float(np.sqrt(((pred_gy - label_gy)[fg] ** 2).mean()))
        fg_rel = float((diff[fg] / label_gy[fg]).mean())
    else:
        fg_mae = fg_rmse = fg_rel = float('nan')

    # peak-region metrics (relative to each case's own max dose)
    lmax = float(label_gy.max())
    if lmax > 0:
        m50 = label_gy > 0.5 * lmax
        m20 = label_gy > 0.2 * lmax
        rel_peak50 = float((diff[m50] / label_gy[m50]).mean()) if m50.sum() else float('nan')
        rel_peak20 = float((diff[m20] / label_gy[m20]).mean()) if m20.sum() else float('nan')
        peak_ratio = float(pred_gy.max() / lmax)
        pl = np.unravel_index(pred_gy.argmax(), pred_gy.shape)
        ll = np.unravel_index(label_gy.argmax(), label_gy.shape)
        peak_dist = float(np.sqrt(sum((a - b) ** 2 for a, b in zip(pl, ll))))
    else:
        rel_peak50 = rel_peak20 = peak_ratio = peak_dist = float('nan')

    pred_n = pred_gy / GLOBAL_MAX
    label_n = label_gy / GLOBAL_MAX
    mse_all = float(np.mean((pred_n - label_n) ** 2))
    psnr_all = 10 * np.log10(1.0 / (mse_all + 1e-12))
    if n_fg > 0:
        mse_fg = float(np.mean((pred_n[fg] - label_n[fg]) ** 2))
        psnr_fg = 10 * np.log10(1.0 / (mse_fg + 1e-12))
    else:
        psnr_fg = float('nan')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if min(pred_n.shape) >= 7:
            ssim_all = float(structural_similarity(label_n, pred_n, data_range=1.0))
            nz = np.argwhere(fg)
            if len(nz) > 0:
                z0, y0, x0 = nz.min(0)
                z1, y1, x1 = nz.max(0) + 1
                p2 = pred_n[z0:z1, y0:y1, x0:x1]
                t2 = label_n[z0:z1, y0:y1, x0:x1]
                ssim_fg = float(structural_similarity(t2, p2, data_range=1.0)) if min(p2.shape) >= 7 else float('nan')
            else:
                ssim_fg = float('nan')
        else:
            ssim_all = ssim_fg = float('nan')

    return dict(mae_gy=mae, rmse_gy=rmse, max_ae_gy=max_ae, baseline_mae_gy=baseline_mae,
                fg_mae_gy=fg_mae, fg_rmse_gy=fg_rmse, fg_rel_err=fg_rel, fg_frac=n_fg / fg.size,
                rel_err_peak50=rel_peak50, rel_err_peak20=rel_peak20,
                peak_ratio=peak_ratio, peak_dist_vox=peak_dist,
                psnr_all=psnr_all, psnr_fg=psnr_fg, ssim_all=ssim_all, ssim_fg=ssim_fg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='*', default=None, help='case ids; default: all in imagesTr')
    parser.add_argument('--out', default=None, help='output folder for predictions/metrics')
    parser.add_argument('--fold', type=int, default=0, help='trained fold to load checkpoint_best from (default 0)')
    parser.add_argument('--trainer',
                        help='trainer class name (determines results folder)')
    spatial_options = parser.add_mutually_exclusive_group()
    spatial_options.add_argument('--cert-spatial', action='store_true',
                                 help='export frozen 80 percent CERT spatial correction on the original grid')
    spatial_options.add_argument('--cert-spatial-pet-gate', action='store_true',
                                 help='export the exploratory PET-gated spatial correction')
    spatial_options.add_argument('--cert-multiscale', choices=('standard', 'weighted', 'conditional'),
                                 help='export a frozen multiscale PET/CT correction after spatial80')
    spatial_options.add_argument('--pdec-regional', '--cert-progressive', dest='pdec_regional', action='store_true',
                                 help='apply PDEC spatial refinement and regional calibration')
    spatial_options.add_argument('--pdec-full', '--cert-progressive-risk', dest='pdec_full', action='store_true',
                                 help='apply full PDEC, including low-dose calibration')
    args = parser.parse_args()
    use_pdec = args.pdec_regional or args.pdec_full
    if args.trainer is None:
        args.trainer = 'nnUNetTrainerDoseRegionPlainAGUA3' if use_pdec else 'nnUNetTrainerDoseRegression'
    spatial_model = None
    if args.cert_spatial or args.cert_spatial_pet_gate or args.cert_multiscale:
        from cert_spatial_postprocess import correct_nifti, load_frozen_model
        spatial_model = load_frozen_model()
    if args.cert_multiscale:
        from cert_multiscale_postprocess import apply_nifti, load_models
        multiscale_models = load_models(args.cert_multiscale)

    global OUT, RESULT
    if args.out:
        OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULT = RESULTS_ROOT / 'Dataset001_DosePred' / f'{args.trainer}__nnUNetPlans__3d_fullres'
    if use_pdec:
        from pdec_inference import check_checkpoint, load_model, original_gate, apply_nifti
        check_checkpoint(RESULT / f'fold_{args.fold}' / 'checkpoint_best.pth')
        pdec_model = load_model(full=args.pdec_full)

    all_cases = sorted(p.stem.rsplit('_0000', 1)[0]
                       for p in (RAW / 'imagesTr').glob('*_0000.nii.gz'))
    cases = [f'case_{c}' if not str(c).startswith('case_') else str(c) for c in (args.cases or all_cases)]
    print(f'{len(cases)} cases to evaluate')

    for name, src in [('dataset.json', PRE / 'dataset.json'), ('plans.json', PRE / 'nnUNetPlans.json')]:
        dst = RESULT / name
        if not dst.exists():
            shutil.copy(src, dst)

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True, device=torch.device('cuda'), verbose=False)
    predictor.initialize_from_trained_model_folder(str(RESULT), use_folds=(args.fold,), checkpoint_name='checkpoint_best.pth')
    device = torch.device('cuda')

    plans_manager = PlansManager(load_json(str(PRE / 'nnUNetPlans.json')))
    configuration_manager = plans_manager.get_configuration('3d_fullres')
    dataset_json = load_json(str(PRE / 'dataset.json'))
    preprocessor = DefaultPreprocessor(verbose=False)
    preprocessor.show_progress_bar = False

    rows = []
    pdec_rows = []
    for case in cases:
        ct = RAW / 'imagesTr' / f'{case}_0000.nii.gz'
        pet = RAW / 'imagesTr' / f'{case}_0001.nii.gz'
        label_file = RAW / 'labelsTr' / f'{case}.nii.gz'
        if not (ct.exists() and pet.exists() and label_file.exists()):
            print(f'[skip] {case}: missing files')
            continue

        data, _, props = preprocessor.run_case([str(ct), str(pet)], str(label_file),
                                               plans_manager, configuration_manager, dataset_json)

        with torch.no_grad():
            logits = predictor.predict_sliding_window_return_logits(torch.from_numpy(data).to(device))
        # network has 2 output channels (background=0, dose=1); take the dose channel
        pred_n = logits.detach().cpu().numpy().astype(np.float32)[1]
        # Apply the locked peak-first refinement used by the archived evaluator.
        pred_n = peak_first(pred_n)
        # Prediction axes follow the configured nnU-Net transpose.
        # Match the archived evaluation convention: resize the label array to the prediction
        # shape, then apply the nnU-Net plan-axis transpose. This is not physical-affine resampling.
        label_img = sitk.ReadImage(str(label_file))
        label_orig = sitk.GetArrayFromImage(label_img).astype(np.float32)  # original (z, y, x)
        orig_target = (pred_n.shape[1], pred_n.shape[0], pred_n.shape[2])  # (z, y, x)
        label_arr = label_orig
        if tuple(label_arr.shape) != orig_target:
            label_arr = resize(label_arr, orig_target, order=1, mode='edge', clip=True, anti_aliasing=False)
        label_n = np.transpose(label_arr, [1, 0, 2])  # -> transposed axes, matches pred_n

        pred_gy = pred_n * GLOBAL_MAX
        label_gy = label_n * GLOBAL_MAX

        m = compute_metrics(pred_gy, label_gy)
        m['case'] = case
        rows.append(m)

        # Save for viewing: resample prediction + label back to the original label shape
        # NOTE: pred_n is in transposed axes (y, z, x); bring it back to (z, y, x)
        # BEFORE resizing, otherwise y and z get swapped in the saved image.
        pred_zyx = np.transpose(pred_n, [1, 0, 2])
        pred_orig = resize(pred_zyx, label_orig.shape, order=1, mode='edge', clip=True, anti_aliasing=False)
        pred_orig_img = sitk.GetImageFromArray(pred_orig.astype(np.float32))
        pred_orig_img.SetSpacing(label_img.GetSpacing())
        pred_orig_img.SetOrigin(label_img.GetOrigin())
        pred_orig_img.SetDirection(label_img.GetDirection())

        # Normalized targets on the original image grid.
        sitk.WriteImage(label_img, str(OUT / f'{case}_original.nii.gz'))
        pred_norm_img = sitk.GetImageFromArray(np.clip(pred_orig, 0, 1).astype(np.float32))
        pred_norm_img.CopyInformation(pred_orig_img)
        sitk.WriteImage(pred_norm_img, str(OUT / f'{case}_predict.nii.gz'))
        # Fixed-simulation Gy versions, not patient-calibrated clinical dose.
        sitk.WriteImage(label_img * GLOBAL_MAX, str(OUT / f'{case}_original_gy.nii.gz'))
        cert_gy = OUT / f'{case}_predict_gy.nii.gz'
        sitk.WriteImage(pred_orig_img * GLOBAL_MAX, str(cert_gy))
        if use_pdec:
            gate = original_gate(predictor, data, pred_orig.shape)
            directory = 'pdec_full' if args.pdec_full else 'pdec_regional'
            corrected = OUT / directory / cert_gy.name
            apply_nifti(cert_gy, pet, ct, gate, corrected, pdec_model)
            corrected_image = sitk.ReadImage(str(corrected))
            corrected_gy = sitk.GetArrayFromImage(corrected_image).astype(np.float32, copy=False)
            reference_gy_original = sitk.GetArrayFromImage(label_img).astype(np.float32, copy=False) * GLOBAL_MAX
            corrected_metrics = compute_metrics(corrected_gy, reference_gy_original)
            corrected_metrics['case'] = case
            pdec_rows.append(corrected_metrics)
            print(f'PDEC output saved to {corrected}; fixed-scale MAE={corrected_metrics["mae_gy"]:.3e}')
        if spatial_model is not None:
            spatial_dir = 'cert_spatial80_pet_gate' if args.cert_spatial_pet_gate else 'cert_spatial80'
            spatial_gy = OUT / spatial_dir / cert_gy.name
            correct_nifti(cert_gy, pet, spatial_gy, GLOBAL_MAX, spatial_model, pet_gate=args.cert_spatial_pet_gate)
            if args.cert_multiscale:
                corrected = OUT / f'cert_multiscale_{args.cert_multiscale}' / cert_gy.name
                apply_nifti(spatial_gy, pet, ct, corrected, args.cert_multiscale, multiscale_models)
        print(f"[{case}] MAE={m['mae_gy']:.3e} Gy/1e8 particles | RMSE={m['rmse_gy']:.3e} | "
              f"fgMAE={m['fg_mae_gy']:.3e} Gy/1e8 particles | fgRelErr={m['fg_rel_err']*100:.1f}% | PSNR_all={m['psnr_all']:.1f} dB | SSIM_all={m['ssim_all']:.4f}")

    if not rows:
        print('No results')
        return

    with open(OUT / 'metrics_summary.json', 'w') as f:
        json.dump(rows, f, indent=2, default=str)
    metadata = {
        "dose_scale": "Gy per fixed 1e8 simulated particles",
        "patient_specific_activity_or_decay_calibration": False,
        "evaluation_grid": "original image grid",
        "split_status": "development evaluation; inspect the split manifest for patient overlap",
    }
    (OUT / 'evaluation_metadata.json').write_text(json.dumps(metadata, indent=2) + "\n", encoding='utf-8')
    if pdec_rows:
        with open(OUT / 'pdec_metrics_summary.json', 'w') as f:
            json.dump(pdec_rows, f, indent=2, default=str)

    print('\n' + '=' * 130)
    print(f"{'case':<12}{'MAE(Gy/1e8)':>12}{'RMSE':>12}{'MaxAE':>12}{'fgMAE(Gy/1e8)':>12}{'fgRelErr':>10}"
          f"{'RelErr50':>10}{'peakRate':>10}{'pkDist':>8}{'PSNR_all':>10}{'SSIM_all':>10}")
    for r in rows:
        print(f"{r['case']:<12}{r['mae_gy']:>12.3e}{r['rmse_gy']:>12.3e}{r['max_ae_gy']:>12.3e}"
              f"{r['fg_mae_gy']:>12.3e}{r['fg_rel_err']*100:>9.1f}%{r['rel_err_peak50']*100:>9.1f}%"
              f"{r['peak_ratio']:>10.3f}{r['peak_dist_vox']:>8.1f}{r['psnr_all']:>10.1f}{r['ssim_all']:>10.4f}")
    keys = ['mae_gy', 'rmse_gy', 'max_ae_gy', 'fg_mae_gy', 'fg_rel_err', 'rel_err_peak50',
            'peak_ratio', 'peak_dist_vox', 'psnr_all', 'psnr_fg', 'ssim_all', 'ssim_fg']
    means = {k: np.nanmean([r[k] for r in rows]) for k in keys}
    print(f"{'MEAN':<12}{means['mae_gy']:>12.3e}{means['rmse_gy']:>12.3e}{means['max_ae_gy']:>12.3e}"
          f"{means['fg_mae_gy']:>12.3e}{means['fg_rel_err']*100:>9.1f}%{means['rel_err_peak50']*100:>9.1f}%"
          f"{means['peak_ratio']:>10.3f}{means['peak_dist_vox']:>8.1f}{means['psnr_all']:>10.1f}"
          f"{means['ssim_all']:>10.4f}")
    print('=' * 130)
    print(f'Predictions & labels saved to: {OUT}')


if __name__ == '__main__':
    main()
