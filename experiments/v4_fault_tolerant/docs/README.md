# DMS02 V7 — exploratory competition-rulebook experiment
The immutable original ZIP is NOT included or edited. Use its extracted `dms02_malek` path as SOURCE. Original ZIP SHA256: 95a7c68da57b762261a27d23f47cefdf51f3d668cf44ca76efc79db7bf097f7a. Includes derived data, nested inner/outer predicted probabilities, predictions, fold details, scenario metrics, uncertainty, bootstrap CI, logs and previous V2 reference. Source hashes are in results/source_hashes.json. Python 3.12; dependencies pinned in requirements.txt.

From this directory:
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python make_data.py /path/to/dms02_malek
for model in A B C mask; do python train.py "$model" clean; done
for regime in N07 N08 N09; do
  for model in C mask; do python train.py "$model" "$regime"; done
done
python evaluate.py /path/to/dms02_malek
python verify.py /path/to/dms02_malek
```
The shipped data.npz allows model fitting directly without the raw source. Rebuilding with the original source checks all saved feature arrays, ordering and labels. For evaluation the original calibration functions are imported from the immutable source.

## Interpretation and caveats
* N01 clean pooled held-out-driver results; N02 same cohort broken down by driver, not independent datasets. N10 A/B/C clean signal subsets (speed, speed+filtered XYZ, all 10 permitted signals). N11 observational weak-label agreement strata and normalized entropy abstention threshold (90% inner nominal target, not guaranteed outer coverage); no label correction and no withholding from primary metrics.
* N03 acceleration Gaussian noise 0.035 nominal G, N04 contiguous speed dropout per segment (up to 100 samples), N05 full X acceleration axis (both signals), N06 30% gain on speed/accel, N12 combined these test perturbations only. N07 approximately half each train segment; N08 random 20% hard-label flips and corresponding cyclic soft-score permutation in train; N09 half positive training cases removed. Inner validation targets and outer targets remain original weak labels. Noise and corruption strengths are analyst-defined, not official numerical settings. One realization per scenario; not formal challenge certification.
* Clean mask-aware augmentation uses two seeded disturbed replicas per window, with equal per-replica normalized sample weights; the final sum of training weights is three times the C model, so effective regularization differs. This is a joint intervention, not an isolated augmentation ablation.
* Configuration C reproduces prior rel_group within 3e-9 raw/inner probabilities. The balanced policy prioritizes macro F1; robust policy uses an inner overall FAR cap 15% and inner per-driver FAR cap 25%, not a guarantee of outer FAR. Both calibrate exclusively on inner out-of-driver predictions. For test-time disturbances the clean calibration stays fixed.
* Hard mask model and fixed UMRG mixture are separate model variants; soft-label modification applies to LR only. Do not select the best outer result as an unbiased performance estimate. Data are repeatedly inspected across research versions, six drivers only; target is a heuristic proxy not independently assessed sleepiness. No physiological ground truth, external test, multiple perturbation seeds, model size/CPU latency or live prototype measured in this run.
* Bootstrap: 2,000 paired driver-cluster resamples, exploratory with six drivers, not confirmatory.
