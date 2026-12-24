# PETDose

PETDose estimates voxel-wise dose distributions from post-treatment PET/CT using a 3D nnU-Net v2 backbone.

## Method

- **Anatomy-Guided PET Modulation (AGPM)** uses a bounded, smoothed CT/PET gate to modulate the PET input.
- **Bounded Hotspot-Weighted Loss (BHWL)** weights squared errors in dilated reference hotspots during training.
- **Progressive Dose Error Calibration (PDEC)** combines spatial refinement, regional calibration and low-dose calibration during inference.

![PDEC spatial refinement, regional calibration and low-dose calibration](assets/pdec.png)

*Progressive Dose Error Calibration (PDEC).*

## Dose prediction examples

![Dose maps, signed errors and dose–volume histograms for two examples](assets/case-level.png)

*Dose predictions and DVHs compared with the MC reference. Dose and error maps are normalised for visualisation.*

## Installation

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

## Data preparation

Prepare a CSV with `case_id,ct,pet,dose` columns as in [the example manifest](configs/manifest.example.csv). Each image is a 3D NIfTI volume. CT, PET and reference dose must share a grid.

```bash
RAW="$nnUNet_raw/Dataset001_DosePred"
PRE="$nnUNet_preprocessed/Dataset001_DosePred"
python scripts/prepare_dataset.py --manifest /path/to/manifest.csv --out "$RAW"
nnUNetv2_plan_and_preprocess -d 1 -c 3d_fullres -np 4
python scripts/repair_preprocessed_targets.py --raw "$RAW" --preprocessed "$PRE/nnUNetPlans_3d_fullres"
python scripts/repair_preprocessed_targets.py --raw "$RAW" --preprocessed "$PRE/nnUNetPlans_3d_fullres" --apply
```

Dose labels are divided by the global reference maximum plus `1e-8`. The scale is saved in `dose_normalization_stats.json`. Predictions are multiplied by the global maximum to restore the reference scale. The reference maps are expressed at the GATE simulation scale for 10⁸ simulated particles.

## Training

The manuscript uses a 70/10/20 volume split. Supply the corresponding case IDs in a split file or generate a reproducible split with the command below. The generated split is a new split and does not reproduce the manuscript case assignments.

```bash
python scripts/generate_holdout.py --raw "$RAW" --splits "$PRE/splits_final.json" --test-list "$PRE/test_cases.txt" --seed 42
bash scripts/run_training.sh 0
```

The proposed trainer uses BHWL and AGPM. Its nnU-Net class identifier is `nnUNetTrainerDoseRegionPlainAGUA3`. Training uses the nnU-Net plans and the validation-loss checkpoint. Set the plan's batch and patch sizes to 2 and 112 × 160 × 128, respectively, for the manuscript configuration.

## Inference

Place the matching network checkpoint and nnU-Net plans in `nnUNet_results`. The supplied PDEC assets are fitted to the matching checkpoint.

```bash
python src/petdose/inference/pdec_inference.py \
  --ct /path/to/ct.nii.gz --pet /path/to/pet.nii.gz \
  --out /path/to/dose.nii.gz --pdec-full
```

For labelled cases, use `evaluate_pdec.py` with `--fold 0 --pdec-full --cases case_0001 --out evaluation/case_0001`. Sliding-window inference uses a step size of 0.5 with mirroring and Gaussian weighting.

## Evaluation

```bash
python scripts/evaluate_metrics.py --reference /path/to/reference.nii.gz \
  --prediction /path/to/prediction.nii.gz --global-max 3.50873e-4
```

The evaluator reports MARE₅₀, MARE₂, MAREg, MAE, PDR, PLE and seven DVH endpoint errors on the original grid. DVH endpoints are evaluated within the reference-dose ROI above 2% of the case peak. Endpoint errors are normalised by the reference peak.
