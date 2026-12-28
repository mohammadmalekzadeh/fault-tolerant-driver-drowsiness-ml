# DMS-02 — Phase 2 domain generalization (exploratory)
This is a separate research experiment, not a production model. No original ZIP member was changed. The previous v1 package is unchanged. The six-driver UAH-DriveSet cohort and weak labels were already inspected in v1, so results are exploratory/existing-dataset validation, not independent confirmation.
## Reproduce
Python 3.12.16; NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, PyTorch 2.5.1+cpu. The source must be extracted separately, and the previous v1 Common60 INV OOF CSV must be available for paired bootstrap. No original raw data or model bundle is redistributed. Run from this directory:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python prepare.py /absolute/path/dms02_malek
for name in inv_group rel_group combined_group combined_class rel_binary dg_tcn42 dg_tcn73; do
  python phase2.py --source /absolute/path/dms02_malek --candidate "$name"
done
python evaluate.py /absolute/path/dms02_malek baseline_v1
python verify.py /absolute/path/dms02_malek
python events.py
```
Original project SHA-256: 95a7c68da57b762261a27d23f47cefdf51f3d668cf44ca76efc79db7bf097f7a. The 34 ZIP members were independently byte-compared against extracted files after experiments.
## Design
- Fixed common60 cohort of 2,786 windows across 6 drivers; 265 weak drowsiness labels. Label is argmax of mean normalized DriveSafe ratios in the most recent 30 samples, not independent physiological drowsiness.
- Original nominal 1 Hz sample cadence and window endpoints retained, no resampling; actual timestamp gaps used for the new derivative features. First 30 historical observations set a reference for the last 30.
- Relative representation: 60 features (per 10 channels: between-half median change, recent and historical IQR, median and 90th percentile absolute derivative, clipped log IQR ratio). Sequence centers accelerometer axes and pitch/roll/yaw on the first-half median and wraps yaw after subtraction. Speed remains uncentered. Full circular statistics were not implemented.
- Candidate definitions: group/class weighted 68-feature INV ensemble, relative-only ensemble, combined 128-feature ensemble with class or driver/class weighting, relative binary hierarchical logistic model, compact gated temporal/statistical fusion (DG-TCN) with two fixed seeds and arithmetic probability ensemble. The group weights equalize every present class across drivers, then across samples. This is group-balanced ERM, not GroupDRO or adversarial domain adaptation.
- DG-TCN has four causal residual blocks with dilations 1,2,4,8 and 8 hidden channels; pooled over 15/30/60 samples; 60 relative stats; sigmoid gated fusion; explicit availability mask and 25% synthetic dropout of one sensor group; 12 epochs, AdamW, two seeds 42 and 73. Mask represents simulated channel absence only, not a validated sensor-health detector. Offset invariance is tested for acceleration, not physiological or mounting changes generally. No external/pretrained data.
- Outer leave-one-driver-out; for each outer driver, five inner driver-held-out fits for each candidate. The 15 pair exclusions are shared symmetrically across folds as computational reuse. All scalers and weights use training folds only. Nested candidate selection maximizes equal-driver mean inner AP (max over EMA alphas); a separate inner-only EMA, calibration and offset procedure matches v1. A third robust offset chooses half mean and half minimum driver recall subject to pooled inner FAR <=15% and maximum inner driver FAR <=25%. These thresholds are not guarantees on held-out drivers.
- Two fixed neural seeds quantify limited initialization sensitivity. They are ensembled, not chosen based on outer results. Classical models use fixed settings. The discrete candidate search is not exhaustive hyperparameter tuning.
- Descriptive marginal shift: Wasserstein distance divided by other-driver IQR; univariate within-driver AUC measures association, not causal or proof of concept shift. The feature families differ, so maxima are not a paired invariant-feature comparison. These analyses are not used in fold fitting.
- Uncertainty: paired cluster bootstrap over six drivers only, shared model training sets and exploratory model choices mean intervals are descriptive, not confirmatory. No new external test set.
## Outputs
results/driver_profile.csv, feature_shift.csv, label_association.csv; source_hashes.json; candidate raw and inner arrays; summary.csv; folds.csv including selected candidate and calibration/offsets; nested_choices.csv; per-model OOF predictions/confusion; cluster_bootstrap.csv; training logs. The cache is regenerated from original inputs and excluded from delivery.
