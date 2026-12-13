#!/usr/bin/env bash
set -euo pipefail

if (($# < 1)); then
  echo "Usage: run_training.sh FOLD [TRAINER_NAME]" >&2
  exit 2
fi

fold=$1
trainer=nnUNetTrainerDoseRegionPlainAGUA3
if (($# >= 2)); then trainer=$2; fi

case "$fold" in
  0|1|2|3|4) ;;
  *) echo "fold must be one of 0, 1, 2, 3, or 4" >&2; exit 2 ;;
esac

exec nnUNetv2_train 1 3d_fullres "$fold" -tr "$trainer"
