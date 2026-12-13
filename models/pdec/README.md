# Frozen PDEC calibration assets

These files implement the frozen PDEC calibration stages. They were renamed to match the manuscript terminology without changing their contents:

- `pdec_regional.npz` — regional calibration model; SHA-256 `48bb041b7ae6d442acffae8978819b9f52e051242bb36d3c433623c120d37f87`.
- `pdec_full.npz` — full PDEC calibration, including the low-dose calibration table; SHA-256 `3e88dbbb052d6b9c4b734bcad56464143b001527a2ceae6a01400f00fa654920`.

The adjacent `.sha256` files contain the same digests. The inference code also checks that the calibration files match the frozen feature-extraction source files. The paper-named modules `pdec_calibration_core.py` and `pdec_low_dose_calibration.py` were moved byte-for-byte from their historical `cert_progressive_*` filenames because the calibration arrays store their source hashes. Do not edit or reformat these modules without regenerating and revalidating the calibration assets.

The calibration is tied to the Fold 0 BHWL + AGPM base checkpoint with SHA-256:

f52565790c2364aca7e288793c62f92810c32925c5cddc132a3dbd3b6e030e70

The checkpoint is not distributed here. The calibration was selected during development and does not establish independent-patient or external validation.
