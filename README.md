# A Robust and Fault-Tolerant Machine Learning Framework for Non-Visual Driver Drowsiness Detection Using Vehicle Dynamic Signals

Research codebase, leakage-corrected evaluation artifacts, historical ablations (`v1`–`v3`), and conference manuscript drafts (**IICAi 2027** track alignment) for the **DMS-02** exploratory study on **UAH-DriveSet**.

> **Status & Scope:** Exploratory retrospective evaluation only. There is no external validation cohort, no physiological ground truth (labels are DriveSafe-derived weak proxies, not KSS/PERCLOS), no clinical or safety certification, and no statistically confirmed overall superiority from the 6-driver paired cluster bootstrap.

## Key Results (Common60, n = 2,786 windows, 6 drivers, 265 drowsy positives)

| Model | Mode | Macro F1 | Recall | FAR | Precision | AUROC | AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FULL` | `balanced` | 0.5783 | 45.28% | 13.65% | 25.86% | 0.7440 | 0.2330 |
| `FULL` | `safety` | 0.5639 | 49.81% | 16.78% | 23.78% | 0.7440 | 0.2330 |
| `INV` | `balanced` | 0.6019 | 47.55% | 13.45% | 27.10% | 0.7772 | 0.2408 |
| `INV` | `safety` | 0.5809 | 53.21% | 15.87% | 26.06% | 0.7772 | 0.2408 |
| `RA_HARD` | `balanced` | 0.5915 | 40.38% | 10.23% | 29.32% | 0.7766 | 0.2738 |
| `RA_HARD` | `safety` | 0.6025 | 49.06% | 12.18% | 29.75% | 0.7766 | 0.2738 |
| `rel_group` | `balanced` | 0.5848 | 48.30% | 10.15% | 33.33% | 0.8018 | 0.2696 |
| `rel_group` | `safety` | 0.5782 | 60.75% | 15.35% | 29.38% | 0.8018 | 0.2696 |
| `rel_group` | `robust` | 0.5985 | 60.38% | 13.57% | 31.87% | 0.8018 | 0.2696 |

* Selected exploratory operating point: **`rel_group` (`robust`)** with `TP=160`, `FN=105`, `FP=342`, `TN=2179`.
* Material failure mode: driver `D5` records `0/32` drowsy detections; peak driver FAR reaches `24.41%` (`D3`); within-segment positive-count-weighted AUROC is `0.5612` vs. pooled `0.8018`.

## Repository Layout

```text
fault-tolerant-driver-drowsiness-ml/
├── .github/workflows/verify.yml      # Automated artifact & OOF verification
├── docs/
│   ├── TECHNICAL_HANDOFF_EN.md
│   ├── START_HERE_FA.md
│   └── REPRODUCE.md
├── paper/
│   ├── icai2027_drowsiness_paper.tex
│   └── icai2027_drowsiness_paper_fa.tex
├── src/dms02/consolidate.py          # Recomputes tables from aligned OOF files
├── experiments/
│   ├── v1_baseline/
│   ├── v2_rel_group/                 # Primary reference candidate (rel_group)
│   └── v3_ablations/                 # Archived negative/exploratory ablations
├── artifacts/
│   ├── evidence/                     # Manifests, OOF CSVs, folds, diagnostics
│   └── results/                      # Verified CSV summaries & verification.log
├── pyproject.toml
├── .gitignore
└── README.md
```

## Quick Reproduction

To verify and regenerate the summary, per-driver, confusion-matrix, and 2,000-draw paired cluster bootstrap tables from the included OOF predictions (no retraining required):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/dms02/consolidate.py
```

### Environment

* Python `3.12.16`
* `numpy==2.3.5`, `pandas==2.2.3`, `scipy==1.17.0`, `scikit-learn==1.8.0`, `joblib==1.5.3`
* Optional for historical retraining: `torch==2.5.1+cpu`, `catboost==1.2.10`

> **Note:** `consolidate.py` expects `evidence/` and `results/` relative to its parent directory (`parents[1]`). Adjust paths or run from the handoff layout if executing outside the default directory structure. Full model retraining requires independently downloading and extracting the original UAH-DriveSet / DMS-02 CSV files.

## Citation & References

If you reference this repository or benchmark protocol, please cite the original dataset paper:

* E. Romera, L. M. Bergasa, and R. Arroyo, *"Need data for driver behaviour analysis? Presenting the public UAH-DriveSet,"* IEEE ITSC, pp. 387–392, 2016.
* S. Kapoor and A. Narayanan, *"Leakage and the reproducibility crisis in machine-learning-based science,"* Patterns, vol. 4, no. 9, p. 100804, 2023.
* I. Gulrajani and D. Lopez-Paz, *"In search of lost domain generalization,"* ICLR, 2021.

## License

This repository is structured for research reproducibility and academic evaluation. Add your chosen license file (e.g., MIT) before public release.