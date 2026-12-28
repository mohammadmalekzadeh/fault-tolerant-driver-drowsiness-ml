# DMS-02 — independent research experiment package

This is a new research directory. It does not update the original ZIP or any original model. It uses the original project's src/common.py, src/features.py, and src/train_final.py read-only, and requires the original extracted project (with data/raw).

## How to reproduce
Python 3.12.16; CPU. Install requirements-classical.txt, then install PyTorch 2.5.1 CPU (for temporal experiments):
```bash
python -m pip install -r requirements-classical.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python temporal.py
python run_experiments.py --source /path/to/dms02_malek --out results --cohort legacy30 --models FULL INV
python run_experiments.py --source /path/to/dms02_malek --out results --cohort common60 --models FULL INV CATBOOST TCN HYBRID RA RA_HARD RA_NOFAULT SEL40 --epochs 12
python test_experiments.py results/legacy30 results/common60
python analyze_results.py results/common60
python evaluate_faults.py --source /path/to/dms02_malek --results results/common60 --model RA
python evaluate_faults.py --source /path/to/dms02_malek --results results/common60 --model HYBRID
```
For stable CPU timing and reproducibility set OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1. The pilot uses seed 42 and fixed 12 epochs, not early stopping, to avoid outer-driver feedback; no hyperparameter search. Optional RA_HARD removes soft targets; RA_NOFAULT removes training-time group dropout. These ablations are not complete until actually executed.

## Protocol
- Legacy30: all original 30-sample windows. Common60: exact subset with 60 historical samples after original warm-up. Nominal 1 Hz; no uniform-time resampling yet. Labels for all models use last 30 observations; no change to weak DriveSafe targets.
- 6 outer held-out drivers, 5 inner validation folds per outer driver, pooled inner predictions for alpha, temperature/bias and thresholds. Equivalent symmetric inner training sets reused (15 unique held-out pairs); final outer training uses five drivers.
- FULL and INV use the original ensemble. CATBOOST uses fixed 200 trees, depth 4, learning rate .06 and train-only class weights.
- TCN uses 4 causal residual blocks (1,2,4,8 dilation), 16 filters, 15/30/60 tail pooling, 7,443 parameters. HYBRID concatenates the temporal and 68 statistical embeddings (10,227 parameters); RA uses a learned reliability gate, 25% chance of dropping one sensor group during training, hard/soft target blend (0.25 soft), 10,771 parameters. No channel corruption is applied to clean test results. Group dropout does not prove real-world robustness; independently evaluate fault scenarios before claiming it.
- Class weights, standardization, model fitting, smoothing/calibration parameters and offset thresholds are derived from training drivers only. Outer test FAR can exceed desired inner constraint; report actual FAR, never retune on test.
- Scores estimate agreement with DriveSafe heuristic labels, not clinical or physiological drowsiness. No real-world deployment claim. 6 drivers are too few to establish broad population generalizability.
- No repeated-seed or external validation yet. Preliminary experiments, not final paper-ready evidence.
- Results CSVs provide window-level out-of-fold predictions, pooled and fold metrics, and confusion matrices. Never compare across cohorts as an architectural effect.

## Additional evaluation notes
SEL40 is an exploratory classical comparison chosen after the first pilot: the original phase6a.py stability ranking is applied only to training drivers and independently in each inner fit. It is not a confirmatory experiment. Model choice after reading outer results makes the entire pilot exploratory; an independent dataset or preregistered future validation is needed.

Synthetic fault tests replay exact outer predictions before applying clean-fold calibration and offsets frozen from inner folds. Known sensor masks are supplied (oracle condition); the test is not a fault detector. Four single-group faults and one dual-group fault are applied to all windows. The test does not cover noise, drift, intermittent faults or automatic quality detection. No medical/road safety claim.

Event metrics use segment-level contiguous predictions with <50% weak drowsy labels as a false episode; monitored duration approximates the first window stride as 10 s. Within-segment AUROC only on segments containing at least 10 positive and 10 negative windows. Paired sign-flip p-values are exploratory, uncorrected and do not account for overlapping training sets. No hypothesis is declared proven.

Original ZIP SHA256: 95a7c68da57b762261a27d23f47cefdf51f3d668cf44ca76efc79db7bf097f7a. All 34 original members were verified unchanged. Original raw files and model are not redistributed in this package.
