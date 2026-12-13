# PETDose: Dose-Aware Anatomy-Guided Learning

*Dose-Aware Anatomy-Guided Learning for Accurate and Efficient Voxel-Wise Dosimetry in 90Y Radioembolization*

PETDose is a research pipeline for predicting a continuous Monte Carlo dose-distribution label from paired CT and PET volumes. The released code covers dataset assembly, nnU-Net planning and preprocessing, continuous-label repair, model training, inference, PDEC post-processing, and evaluation.

Source repository: <https://github.com/Haitao-Lee/petdose>

This release is scoped to the current proposed-method pipeline. It does not vendor nnU-Net, third-party baseline repositories, or superseded exploratory training branches.

The proposed pipeline combines:

1. **BHWL (Bounded Hotspot-Weighted Loss):** a region-weighted mean-squared error. For each training patch, voxels at or above 20% of that patch's target maximum define the hotspot. A 3 × 3 × 3 max-pooling operation dilates this region by one voxel. The loss is the mean of (1 + 4H)(prediction − target)², where H is the dilated binary hotspot mask. The released BHWL trainer disables peak oversampling.
2. **AGPM (Anatomy-Guided PET Modulation):** a gate is predicted from CT and PET using a 3D convolutional block, smoothed with a fixed separable kernel, and used to modulate PET as PET' = PET × (1 + 0.6g) before the 3D U-Net backbone.
3. **PDEC (Progressive Dose Error Calibration):** spatial refinement, regional calibration, and low-dose calibration are applied progressively at inference. The full PDEC configuration uses the frozen regional model and low-dose calibration table with the `--pdec-full` option.

The neural backbone is the nnU-Net v2 3D PlainConvUNet implementation. The custom trainers extend nnU-Net v2; this repository does not redistribute nnU-Net itself.

## Important scope and interpretation

- The target values use the dataset's fixed Monte Carlo simulation convention. For the archived data, the reported scale is Gy per fixed 1 × 10⁸ simulated particles. It is **not** a patient-specific, time-integrated Y-90 treatment dose. The code does not apply a patient's administered activity, decay integration, or an activity-based clinical scaling factor.
- The data preparation script computes one global maximum, G, across the manifest and writes normalized labels as dose / (G + 10⁻⁸). The trainer restores the label scale by multiplying by G. The current archived value is approximately 3.508731 × 10⁻⁴ on the fixed-simulation Gy scale; new datasets get their own value. Metric keys ending in _gy are retained for compatibility, but the reported MAE unit is fixed-simulation Gy per 10⁸ simulated particles, not patient-calibrated clinical Gy.
- The archived split is sample-level, not patient-level. The original 100 volumes represent repeated samples from 22 patients; 18 of the 20 Fold 0 development samples come from patients also represented in training. Results from this split are development results, not patient-independent test performance.
- G is computed before cross-validation from all samples in the manifest, matching the archived workflow. This uses validation-sample label maxima and must be disclosed when describing the experiment. For a new study, consider estimating normalization values on training data only and defining patient-level splits before fitting any preprocessing or calibration.
- The archived PDEC calibration arrays were fitted during development and are locked to one specific Fold 0 BHWL + AGPM checkpoint by SHA-256. The expected checkpoint SHA-256 is `f52565790c2364aca7e288793c62f92810c32925c5cddc132a3dbd3b6e030e70`. That checkpoint is not included. Its nnU-Net trainer folder retains the historical identifier `nnUNetTrainerDoseRegionPlainAGUA3`; a newly trained checkpoint will fail the lock and requires a newly fitted calibration on development data.
- No patient data, trained network checkpoints, training logs, or environment directories are included. Do not upload patient-derived files unless the data provider has authorized redistribution.
- No software license is assigned in this repository. Select a license that is compatible with the project ownership and the licenses of all included code before making the repository public. nnU-Net v2 remains a separately installed dependency.

## Repository layout

~~~text
GitHub_Release/
├── CODE_PROVENANCE.md
├── configs/
│   └── manifest.example.csv
├── models/
│   └── pdec/
│       ├── pdec_regional.npz
│       ├── pdec_regional.sha256
│       ├── pdec_full.npz
│       ├── pdec_full.sha256
│       └── README.md
├── scripts/
│   ├── generate_splits.py
│   ├── install_trainers.py
│   ├── prepare_dataset.py
│   ├── repair_preprocessed_targets.py
│   └── run_training.sh
├── src/petdose/
│   ├── inference/
│   │   ├── pdec_calibration_core.py
│   │   ├── pdec_inference.py
│   │   ├── pdec_low_dose_calibration.py
│   │   ├── cert_multiscale_postprocess.py  # legacy shared feature utilities
│   │   ├── cert_spatial_postprocess.py     # legacy utility for the locked PDEC trees
│   │   └── evaluate_pdec.py
│   └── trainers/
│       ├── nnUNetTrainerDoseAGUA.py
│       ├── nnUNetTrainerDoseAGPM.py
│       ├── nnUNetTrainerDoseBHWL.py
│       └── nnUNetTrainerDoseRegression.py
└── requirements.txt
~~~

The PDEC core and low-dose calibration modules use the paper's method names. Two imported feature-utility modules retain legacy `CERT` filenames because the frozen PDEC source fingerprint depends on their unchanged interfaces. Their optional standalone CERT experiment modes require calibration files that are not included; those modes are not part of the proposed PDEC pipeline.

| Paper component | Release implementation |
| --- | --- |
| BHWL | `trainers/nnUNetTrainerDoseBHWL.py` (`BoundedHotspotWeightedLoss`) |
| AGPM | `trainers/nnUNetTrainerDoseAGPM.py` (`AGPMGate`, `AGPMWrapper`) |
| PDEC spatial refinement (SR) | `inference/evaluate_pdec.py` and `inference/pdec_inference.py` |
| PDEC regional calibration (RC) | `inference/pdec_calibration_core.py` |
| PDEC low-dose calibration (LDC) | `inference/pdec_low_dose_calibration.py` |

## Environment

The original training environment used Python 3.13.13, nnU-Net v2 2.8.1, PyTorch 2.5.1 with CUDA 12.1, NumPy 2.5.1, SimpleITK 2.5.6, blosc2 4.9.1, nibabel 5.4.2, scikit-image 0.26.0, and SciPy 1.18.0. Install a PyTorch build that matches the CUDA driver on the target machine; the requirements file does not select a CUDA wheel index.

Install the dependencies in a dedicated environment:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

Set the nnU-Net paths before planning, training, or inference:

~~~bash
export PETDOSE_ROOT=/path/to/GitHub_Release
export nnUNet_raw="$PETDOSE_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$PETDOSE_ROOT/nnUNet_preprocessed"
export nnUNet_results="$PETDOSE_ROOT/nnUNet_results"
~~~

Keep datasets, preprocessed arrays, predictions, and checkpoints outside the Git-tracked source files. The repository's .gitignore excludes the standard nnU-Net directories and common medical-image and checkpoint formats.

## Prepare a dataset

Obtain paired CT, PET, and dose files from an authorized source. The CSV manifest uses one row per sample, with these columns:

| Column | Meaning |
| --- | --- |
| case_id | Unique, filesystem-safe sample identifier |
| ct | Path to a 3D CT NIfTI volume |
| pet | Path to its paired 3D PET NIfTI volume |
| dose | Path to the corresponding continuous dose-label NIfTI volume |

Relative paths are resolved from the manifest's directory. CT and PET must match in shape, spacing, origin, and direction. The dose shape must match CT. By default its full geometry must also match CT.

For the archived data only, the dose array was flipped along its Y axis and assigned the CT geometry before training. This is reproduced by the explicit flag below. The operation is an array-axis transform, not physical-space registration; verify it against the data provider's geometry before using it on another dataset.

~~~bash
python scripts/prepare_dataset.py \
  --manifest /path/to/manifest.csv \
  --out "$nnUNet_raw/Dataset001_DosePred" \
  --flip-dose-y
~~~

Omit --flip-dose-y if the source dose already has the correct geometry and orientation. The script refuses to write into a non-empty output directory and never alters the manifest source files.

The script calculates G as the maximum dose over all manifest samples, normalizes each label by G + 10⁻⁸, writes float32 labels, and saves dataset metadata and dose_normalization_stats.json. Confirm that the input dose values follow the fixed-simulation scale described above before using this workflow.

## Plan and preprocess

Run nnU-Net's normal planning and preprocessing for the 3D full-resolution configuration. Do not enable its segmentation-integrity check: this project uses continuous regression labels rather than discrete segmentation classes.

~~~bash
nnUNetv2_plan_and_preprocess -d 1 -c 3d_fullres -np 4
~~~

The default nnU-Net segmentation preprocessor can cast continuous labels to integer labels. Restore the cached float32 regression targets after preprocessing. The first command is a dry run; inspect the case count and shapes before applying the replacement:

~~~bash
PRE="$nnUNet_preprocessed/Dataset001_DosePred/nnUNetPlans_3d_fullres"
python scripts/repair_preprocessed_targets.py \
  --raw "$nnUNet_raw/Dataset001_DosePred" \
  --preprocessed "$PRE"

python scripts/repair_preprocessed_targets.py \
  --raw "$nnUNet_raw/Dataset001_DosePred" \
  --preprocessed "$PRE" \
  --apply
~~~

This repair reproduces the archived array-shape resampling and plan-axis transpose used to create the continuous .b2nd targets. It does not perform physical-affine resampling. Inspect the plan transpose and input geometry if adapting the workflow to another dataset.

Create the deterministic sample-level folds:

~~~bash
python scripts/generate_splits.py \
  --raw "$nnUNet_raw/Dataset001_DosePred" \
  --out "$nnUNet_preprocessed/Dataset001_DosePred/splits_final.json" \
  --folds 5 \
  --seed 42
~~~

This reproduces the archived random sample-level split. It does not group samples by patient. If multiple volumes belong to the same patient, construct patient-level partitions before model development when the intended evaluation is patient-independent.

## Train the proposed backbone

Install the custom trainer modules into the active nnU-Net v2 package. The installer refuses to replace a different module unless --overwrite is given.

~~~bash
python scripts/install_trainers.py
bash scripts/run_training.sh 0 nnUNetTrainerDoseRegionPlainAGUA3
~~~

The final backbone combines BHWL and AGPM and uses the nnU-Net 3D full-resolution plan. The implementation is in the paper-named `nnUNetTrainerDoseBHWL.py` and `nnUNetTrainerDoseAGPM.py` modules. The trainer class and saved-results folder deliberately retain the historical identifier `nnUNetTrainerDoseRegionPlainAGUA3` so the archived Fold 0 checkpoint remains discoverable. The command above trains Fold 0; pass another fold number from 0 to 4 to train a different fold.

The trainer's BHWL target threshold is computed per patch. The loss is the mean of squared voxel errors multiplied by 5 in the one-voxel-dilated hotspot and by 1 elsewhere. No peak oversampling is enabled in the final RegionPlain configuration.

Other inherited nnU-Net v2.8.1 settings are SGD with Nesterov momentum 0.99, weight decay 3 × 10⁻⁵, initial learning rate 0.01, 1,000 epochs, 250 training iterations and 50 validation iterations per epoch. Batch size and patch size come from the generated 3D full-resolution plan.

PDEC is a separate inference-time calibration stage. Training the backbone does not refit the PDEC calibration assets.

### Learning-rate implementation note

The released trainer overrides nnU-Net's on-train-epoch-start hook to reset its loss history but does not call the parent hook. In nnU-Net v2.8.1, the parent hook advances the PolyLRScheduler. As a result, the scheduler is constructed but is not stepped by this trainer; the archived checkpoint retained the initial learning rate of 0.01 for the run. This release preserves that behavior to match the archived model. Adding the missing parent call would change the training protocol and should be treated as a new experiment, with a newly trained checkpoint and a separately refitted PDEC calibration.

## Inference and evaluation

### Evaluate labelled development samples

This command writes the base prediction, PDEC output, per-sample metrics, and evaluation metadata. Replace the example sample identifier with one present in imagesTr and labelsTr.

~~~bash
python src/petdose/inference/evaluate_pdec.py \
  --fold 0 \
  --trainer nnUNetTrainerDoseRegionPlainAGUA3 \
  --cases case_0001 \
  --out "$PETDOSE_ROOT/evaluation/fold0_pdec" \
  --pdec-full
~~~

PDEC metrics are written separately to pdec_metrics_summary.json. The metrics use the original image grid and fixed-simulation label scale. The dose values are not clinical activity-calibrated Gy.

The archived evaluator uses the best checkpoint, sliding-window inference with a 0.5 tile step, Gaussian blending, and mirror test-time augmentation. It exports both the base prediction and the PDEC result.

### Predict an unlabelled CT/PET pair

When the exact checkpoint required by the archived calibration is available in nnUNet_results, the PDEC wrapper can run the backbone and calibration directly:

~~~bash
python src/petdose/inference/pdec_inference.py \
  --ct /path/to/ct.nii.gz \
  --pet /path/to/pet.nii.gz \
  --out /path/to/output/predicted_dose.nii.gz \
  --pdec-full
~~~

The output NIfTI is written on the CT grid. Inputs must share the same 3D grid. Alternatively, pass a matching precomputed initial prediction and AGPM gate with `--base-dose` and `--gate`. The wrapper checks calibration-file checksums, inference-code fingerprints, and the expected Fold 0 base-checkpoint SHA-256 before prediction.

If the checkpoint check fails, do not disable it to force an output. Refit and validate the calibration for the new checkpoint using development data, then lock the new artifacts and their provenance.

## Data processing and inference notes

- The nnU-Net backbone receives per-volume normalized CT/PET channels according to the generated nnU-Net plans. Its PET input therefore does not retain an absolute per-patient activity scale.
- PDEC reads the original-grid PET volume and internally rescales its positive values using its spatial integral and voxel volume. This is a shape/relative-distribution feature, not a retained absolute activity measurement.
- PDEC's dose features use a numerical reference of 10⁻⁷ in the fixed-simulation Gy convention. This is an internal feature scale, not a conversion from simulated dose to patient-specific clinical dose.
- Prediction arrays, labels, and calibration files must share the expected grid and code fingerprint. The inference functions stop on grid mismatches or checksum mismatches.
- The frozen calibrators were selected and evaluated during development. Their release does not establish independent-patient performance or external generalization.

## Reproducibility and limitations

Record the data-provider version, sample-to-patient mapping, label-generation protocol, G, nnU-Net plans, split manifest, checkpoint hash, and calibration hashes for each run. Do not compare the fixed-simulation label scale directly with clinical Y-90 tumour D90 values in Gy without a validated patient-specific activity/time-integral conversion.

The archived experiment's Fold 0 is a development evaluation with patient overlap. A patient-level independent test cohort and an externally validated clinical-dose conversion are required before making patient-generalization or absolute-dose claims.

## Citation

When using this code, cite the PETDose manuscript after its bibliographic details are finalized and cite nnU-Net v2 and the original data/simulation source according to their respective requirements. No author names, email addresses, or contact details are included here.
