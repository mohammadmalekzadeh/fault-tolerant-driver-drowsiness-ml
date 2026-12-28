# Reproduction
1. The final package is a handoff, not a deployment binary. The original DMS-02 ZIP must be extracted independently for model retraining; it is not redistributed.
2. With Python 3.12.16 and numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, run from the final package:
```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python code/consolidate.py
```
This verifies and regenerates tables from the included OOF files without original data or training. For full research reruns extract the three prior archives and follow each included README. The primary method is v2 rel_group, not v3 nested_select. v1 FULL/INV and RA_HARD are the nested common60 comparators. v2 evaluate.py expects all listed candidate OOF arrays; included results allow exact evaluation rerun. Use existing archive instructions for full candidate training. PyTorch 2.5.1+cpu and CatBoost 1.2.10 needed only for respective historical optional models.
3. Source integrity: SHA-256 manifest in evidence/source_hashes.json; original ZIP and all 34 original members checked, earlier archives byte-identical.
4. No extra model fit was performed in this consolidation. The 2,000 paired driver bootstrap draws recompute from previously generated OOF data, and do not retrain models. No external validation. 
