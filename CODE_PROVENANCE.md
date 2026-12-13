# Code provenance and release changes

## Included implementation

- Trainer modules were copied from the active nnU-Net v2 custom trainer installation used by the project. Public module, loss, gate, and wrapper names use BHWL and AGPM, matching the manuscript. The historical trainer class ID remains unchanged so the archived checkpoint can still be located; the training computation is preserved.
- The final inference and evaluation path was copied from the project implementation. Machine-specific dataset and result paths were replaced with environment-based paths. The PDEC entry point and calibration modules now use the manuscript's PDEC terminology. Evaluation writes PDEC metrics separately from base-model metrics and records the fixed-simulation dose scale in a metadata file.
- Dataset assembly, fold generation, and continuous-target repair are portable command-line scripts based on transformations used in the archived workflow. The scripts write to an explicit output location and do not modify manifest source files. Applying the cached-target repair requires the explicit --apply flag.
- The frozen PDEC feature modules `pdec_calibration_core.py` and `pdec_low_dose_calibration.py` were renamed byte-for-byte from their historical filenames because calibration arrays store their source hashes. The calibration arrays were renamed to `pdec_regional.npz` and `pdec_full.npz` without changing their contents. Source fingerprints and artifact hashes must be checked before release.

## Deliberately not included

- Patient images, dose labels, patient-to-sample mappings, preprocessing caches, training checkpoints, logs, and the parent repository's Git metadata.
- Third-party neural-network repositories and historical exploratory training branches. Install nnU-Net v2 separately; consult the original method repositories for their baseline implementations and licenses.
- The Fold 0 base checkpoint required by the archived calibration. Its expected SHA-256 is documented in README.md and the calibration asset notes.

## Release checks

- Python syntax compilation for all release Python files.
- SHA-256 verification of both PDEC calibration assets and their sidecars, plus embedded source-fingerprint checks for the renamed PDEC modules.
- Text scan for machine-specific paths, credential patterns, contact details, and dataset/result/Git metadata folders in the release directory.

No training or patient-volume inference was run while preparing this release folder.
