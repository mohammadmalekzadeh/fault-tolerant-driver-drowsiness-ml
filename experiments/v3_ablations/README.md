# DMS-02 v3 — weak-label audit and context/ranking ablation
Exploratory research on the same six drivers and same 2,786 Common60 windows as v1/v2. No external reference label or independent dataset. Weak target is argmax of mean normalized DriveSafe heuristic ratios, not measured physiological drowsiness. No original ZIP modification. Model scores must not be interpreted as road safety certification.
## Reproduction
Python 3.12.16; numpy 2.3.5; pandas 2.2.3; scipy 1.17.0; scikit-learn 1.8.0; joblib 1.5.3. No new neural model training. Original archive SHA-256 95a7c68da57b762261a27d23f47cefdf51f3d668cf44ca76efc79db7bf097f7a. Extract original separately. Use shell from this directory:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python prepare.py /absolute/path/dms02_malek
python audit_labels.py /absolute/path/dms02_malek
cp baseline_v2/rel_group_pred.npz results/
for c in confidence context context_confidence stable30 rank rank_context; do
  python phase3.py --source /absolute/path/dms02_malek --candidate "$c"
done
python evaluate.py /absolute/path/dms02_malek
python events.py
python verify.py /absolute/path/dms02_malek
```
The archived v2 relative-group raw/inner OOF is included as baseline, not used to fit candidate models. To retrain baseline independently, use v2 prepare and phase2.py --candidate rel_group. Reproduced cache and context arrays are excluded from delivery. Re-running prepare regenerates dataset, cohort and input hashes. 
## Audit
Margin is largest minus second-largest soft score; low margin < .15; mixed purity < .8; alternative weak label by row-wise plurality or first/last 10 sample ratio means; these are sensitivity tests, not true label validation. Canonical hard label retained for all evaluations including one floating-point near-tie. Road category is a descriptive field from OSM, not a feature; its alignment is checked by matching all segment/timestamp keys. No coordinates or raw data are shipped. No changes to canonical labels. 
## Fixed candidates and ablations
Relative-group (60 features, v2) vs confidence (bounded 0.5+.5*margin*purity normalized separately within driver/class; same ensemble); context (12 past-only context proxies from vehicle speed, steering-course variation and acceleration changes), context+confidence (factorial combination), stable30 (30 relative features selected by mean training driver AUC direction / dispersion, interleaved positive/aggressive classes), rank (same ensemble plus segment-balanced within-segment positive/negative ranking logit), rank_context (context + ranking). Context is an observable proxy, not verified route or trip type. No map features. Ranking differences use only training segments, random pairs fixed seed 42, both orderings, max 256 pairs per eligible segment (>=3 samples each class), logistic ranker intercept disabled; blend equal logit weights with ensemble drowsy score, rank score centered on training median. Other class proportions preserved. No inference-time access to other segment samples beyond the 60 observations. Classical parameters fixed from v2. 
## Evaluation
21 fits per candidate (6 outer drivers, 15 symmetric pair-exclusion inner fits); all feature selection, scales, weights, fitting, calibration/EMA/offset selection confined to training drivers; no test-driver-specific tuning. Nested choice uses mean per-driver inner AP; no seed selection. Robust offset same as v2 (pooled inner FAR <=15%, per-driver <=25%, maximize average of minimum and mean recall); strict10 adds inner pooled <=10%, per-driver <=20%. Threshold limits verified only on inner fold, not guaranteed outer. All candidates, including failed ones, retained. Bootstrapped paired differences against v2 Relative-Group same mode (strict10 compared against v2 robust) resample 6 driver clusters; exploratory uncertainty due limited groups and reused dataset.
## Files
results/label_error_windows.csv, numeric_ties.csv, driver_label.csv, driver_class_label.csv, segment_error.csv, road_error.csv, margin_error.csv, purity_error.csv; candidate OOF probabilities, fold metrics, nested choices, confusion matrices, event metrics; stable30 feature choices, cluster bootstrap, source hashes and logs. Output includes weak labels and derived predictions, not original signals.
