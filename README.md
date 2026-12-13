# PETDose

PETDose predicts voxelwise dose maps from post-treatment PET/CT for yttrium-90 (⁹⁰Y) radioembolization. We train a 3D nnU-Net v2 to reproduce Monte Carlo reference maps and calibrate its predictions on the original image grid.

This repository contains the data preparation scripts, training code and inference pipeline, including the fitted PDEC calibration files. Reproducing the archived experiment also requires access to the study data and original network checkpoint.

## Method

- **Anatomy-Guided PET Modulation (AGPM)** learns a spatial gate from CT and PET. The gate is smoothed and used to modulate the PET channel before it enters the backbone. The CT channel passes through unchanged. [AGPM code](src/petdose/trainers/nnUNetTrainerDoseAGPM.py)
- **Bounded Hotspot-Weighted Loss (BHWL)** gives voxels near a reference dose hotspot more weight during training. Within each patch, we threshold the reference at 20% of its maximum and dilate the mask by one voxel in all directions. Squared errors inside the mask receive weight 5 and the rest receive weight 1. [BHWL code](src/petdose/trainers/nnUNetTrainerDoseBHWL.py)
- **Progressive Dose Error Calibration (PDEC)** applies spatial refinement (SR), regional calibration (RC) and low-dose calibration (LDC) after training. Regional calibration uses the initial dose prediction, the AGPM gate and features from the original PET/CT. [PDEC code](src/petdose/inference/)

## Setup

Use Bash on a CUDA-capable machine with a PyTorch build that matches your Python and CUDA setup. The archived trainer uses nnU-Net v2.8.1.

```bash
git clone https://github.com/Haitao-Lee/petdose.git
cd petdose
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export PETDOSE_ROOT="$PWD"
export nnUNet_raw="$PETDOSE_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$PETDOSE_ROOT/nnUNet_preprocessed"
export nnUNet_results="$PETDOSE_ROOT/nnUNet_results"
python scripts/install_trainers.py
```

## Prepare the data and train

**1. Assemble the dataset.** Start with the [example manifest](configs/manifest.example.csv). Use one row per sample with a unique case ID and paths to the CT, PET and continuous reference dose, all as 3D NIfTI files. Relative paths are resolved from the manifest's folder. Use a common image grid for all three volumes.

```bash
python scripts/prepare_dataset.py \
  --manifest /path/to/manifest.csv \
  --out "$nnUNet_raw/Dataset001_DosePred"
```

For the archived dataset, add `--flip-dose-y` to reproduce the array flip and CT geometry assignment used to prepare those labels. That option assumes a known orientation discrepancy. Check image alignment before using it on other data.

**2. Preprocess continuous targets.** Run nnU-Net planning, then restore the floating point dose targets in the preprocessing cache. The standard segmentation preprocessor can round continuous labels. Inspect the dry run before applying the repair.

```bash
nnUNetv2_plan_and_preprocess -d 1 -c 3d_fullres -np 4

RAW="$nnUNet_raw/Dataset001_DosePred"
PRE="$nnUNet_preprocessed/Dataset001_DosePred"
python scripts/repair_preprocessed_targets.py --raw "$RAW" --preprocessed "$PRE/nnUNetPlans_3d_fullres"
python scripts/repair_preprocessed_targets.py --raw "$RAW" --preprocessed "$PRE/nnUNetPlans_3d_fullres" --apply
```

**3. Choose a split and train.** The commands below recreate the archived sample-level folds and train Fold 0. For a new patient-level evaluation, provide a split that keeps each patient's samples together.

```bash
python scripts/generate_splits.py --raw "$RAW" --out "$PRE/splits_final.json" --folds 5 --seed 42
bash scripts/run_training.sh 0
```

The backbone uses BHWL and AGPM. Its checkpoint directory retains the original nnU-Net trainer name, `nnUNetTrainerDoseRegionPlainAGUA3`. The archived run used a constant learning rate of 0.01 because the trainer's epoch hook never advanced the polynomial scheduler. See the [implementation notes](CODE_PROVENANCE.md).

## Run inference

The supplied PDEC files are tied to the original Fold 0 checkpoint. To use them, place that checkpoint and its nnU-Net plans and dataset metadata in the corresponding folder under `nnUNet_results`. The image-to-dose command also reads `dose_normalization_stats.json` from `$nnUNet_raw/Dataset001_DosePred`. See the [calibration notes](models/pdec/README.md) for the expected checkpoint hash. A newly trained backbone requires a separate calibration fit.

```bash
python src/petdose/inference/pdec_inference.py \
  --ct /path/to/ct.nii.gz \
  --pet /path/to/pet.nii.gz \
  --out /path/to/predicted_dose.nii.gz \
  --pdec-full
```

This writes a dose map on the CT grid. For a labelled sample, use the evaluator to save the initial and calibrated predictions alongside per-sample metrics. Replace the example case ID with one from your split.

```bash
python src/petdose/inference/evaluate_pdec.py \
  --fold 0 --cases case_0001 \
  --out "$PETDOSE_ROOT/evaluation/fold0_pdec" \
  --pdec-full
```

The evaluator writes calibrated predictions to `pdec_full/` and their original-grid metrics to `pdec_metrics_summary.json`.

## Interpreting the output

The prediction and MAE use the archived Monte Carlo label scale. The data source reports dose in Gy for a simulation with 10⁸ particles. The original tally normalisation remains unverified. A patient-specific cumulative absorbed dose would require activity and time integration, which are outside this workflow.

Data preparation divides dose by `G + 1e-8`, where `G` is the maximum reference dose over the manifest. Inference multiplies the network output by `G` to restore the archived scale. In the original workflow, `G` was calculated across all 100 volumes before splitting. Those volumes came from 22 patients. Of the 20 Fold 0 development samples, 18 came from patients who also contributed training samples.
