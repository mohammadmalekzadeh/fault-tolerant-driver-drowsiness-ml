# DMS-02 | Final technical handoff (exploratory research)
Status: completed internal retrospective experiments; no external validation, no locked independent test cohort, no trained deployment artifact. This is a technical evidence handoff, not a finished manuscript. The original source and all previous archives remain unchanged.

## Research question and cautious contribution
Can a lightweight, past-only relative representation and driver/class-balanced empirical risk minimization improve agreement with drowsiness-associated DriveSafe behavior labels across held-out drivers, while reporting false alarms and intra-trip discrimination? The contribution is a documented comparative study, leakage-corrected re-evaluation of the supplied DMS-02 baseline, and an empirical examination of driver and trip variability. Neither algorithmic novelty nor statistically established superiority is claimed. Similar temporal sensor-fusion approaches on UAH-DriveSet already exist [1,2], and domain-generalization model selection is an established methodological concern [4]. The specific observed gap between pooled and within-segment discrimination should be treated as a dataset-specific finding, not a claim that no prior research studied it.

Suggested descriptive title: **Driver-Independent Assessment of Causal Relative Vehicle-Signal Features under Weak Supervision: An Exploratory Study on UAH-DriveSet**.

## Data and target
- Original supplied ZIP: dms02_malek (1).zip; SHA-256 95a7c68da57b762261a27d23f47cefdf51f3d668cf44ca76efc79db7bf097f7a. Code audit refers to its source path and line numbers. The six merged CSVs are required separately; they are not redistributed.
- Original dataset article: Romera et al. [1]. Source project includes six drivers, 30,929 raw observations, 30,497 after cleaning, 41 segments. Duplicate timestamps removed (9 total), trip-reset and gaps >3 s split segments, trip starts trimmed by 10 s, warm-up 10 observations.
- Legacy30 contains 2,908 windows; comparison uses ONLY exact shared Common60 subset (2,786). Label counts 2,049 normal, 265 drowsy-associated, 472 aggressive. 9.51% positive prevalence. Stride 10 observations; 60-observation inputs; 30-observation target. Nominal 1 Hz but no regular time-grid interpolation.
- Normalize three original nonnegative DriveSafe ratios in each row by their sum. Average them over the latest 30 observations; hard label = argmax of mean, class IDs normal=0, drowsy=1, aggressive=2. This is a heuristic proxy (see original features.py lines 127–147), NOT KSS, PERCLOS or independently medically measured sleepiness. The original dataset study describes performed driving behaviors; supplied project target uses these scores rather than an independently verified physiological label. Overlapping windows are dependent.
- No video, GPS position, road-type label or future observations enter the final feature vector. Road category was used only for exploratory audit. Statistical “causal” here means past-only at inference, not causal inference.

## Frozen candidate: Relative-Group (v2)
Ten channels in source order: speed, axf, ayf, azf, ax, ay, pitch, roll, yaw, dcourse. Inputs are the 60 samples ending at prediction instant; first 30 A, last 30 B. Subtract first-half median from acceleration axes and pitch/roll/yaw only (indices 1–8). Wrap centered yaw and yaw differences to [-180,180). Do not center speed/dcourse; no full circular statistics. For each channel:
1. median(B) - median(A).
2. IQR(B), i.e. q75-q25.
3. IQR(A).
4. median(abs(difference(B)/actual timestamp gap)).
5. 90th percentile(abs(difference(B)/actual timestamp gap)).
6. clipped log[(IQR(B)+1e-5)/(IQR(A)+1e-5)] in [-8,8].
The derivative excludes A/B boundary, uses 29 consecutive differences within B. 6 statistics × 10 = 60 features. Static accelerometer offset invariance tested numerically for direct features; not proof of arbitrary sensor orientation or mounting invariance.

Class/driver-balanced empirical risk: for training class c, let G_c = count of training drivers containing c, and n_gc = sample count of driver g and class c. Unnormalized sample weight 1/(G_c*n_gc); divide by average training weight. Thus each present class has equal mass and, within class, each driver contributes equal mass. This is not GroupDRO or adversarial domain adaptation.
- LogisticRegression C=.3, max_iter=1500; StandardScaler fitted only on training, clip scaled features [-12,12].
- HistGradientBoostingClassifier depth=3, learning_rate=.06, max_iter=100, min_samples_leaf=20, l2_regularization=2, early_stopping=False, random_state=42; unscaled input. Both fit with same weights.
- Mean of the two predicted class probability vectors.
- Causal EMA within each segment, reset at boundaries: s_t = alpha*p_t + (1-alpha)*s_(t-1), first state = p_0. Select alpha from original grid using inner OOF AP.
- Apply same temperature/bias calibration as original baseline: softmax(log(clipped smoothed probability)/T + [0,b_d,b_a]). Fit exclusively on inner out-of-fold predictions. Decision = argmax(log calibrated probability + [0,o_d,o_a]).
- Three policies: balanced maximizes inner macro-F1; safety maximizes inner drowsy recall under pooled FAR <=15% (tie-break F1); robust grid o_d=-1..4 and o_a=-1..2 in .25 steps, maximizes 0.5*mean-driver recall +0.5*min-driver recall +0.001*macro-F1, subject to inner pooled FAR <=.15 and max-driver FAR <=.25. If no feasible candidate, disable drowsy class (fallback). The FAR cap is NOT guaranteed in a new driver. “Robust” is the policy name, not a robustness certification.
Exact code: previous_experiments/v2 archive, prepare.py: relative(); phase2.py: weights(), classical(); evaluate.py: robust_offset(); run_experiments.py: calibrate(). Model recipe fixed for handoff, chosen after prior outer results were seen. No final all-driver fit is claimed.

## Leakage-corrected evaluation
Original train_final.py lines 167–182: outer LODO probabilities pooled, then labels of every held-out driver used for selection of EMA alpha, calibration and offsets. These postprocessed OOF scores are not unbiased test estimates. We used the original FULL learner (83 features) and INV (68) but evaluated on common60 with nested calibration. FULL is not a verbatim re-evaluation of the original full 30-window cohort or its stored production bundle.
Outer six LODO splits (5 train, 1 held-out driver); for each, five inner driver held-outs (4 train, 1 validate). Fifteen symmetric inner exclusion pairs reused computationally. No driver or segment shared across train/test; transforms fitted train-only; inner OOF used to select smoothing/calibration/decision parameters; evaluation only on outer driver. All variants compared on identical keys and canonical labels. Model development across phases was exploratory and the outer set has been inspected repeatedly; internal nested evaluation does not erase research-selection bias. No independent dataset, no confirmatory inference.

## Results
Results in results/main_metrics.csv are recomputed from actual OOF probabilities/predictions and independently aligned. All modes:
| Model | Mode | Macro F1 | Recall | FAR | AUROC | AP |
|---|---|---:|---:|---:|---:|---:|
| FULL | balanced | .5783 | .4528 | .1365 | .7440 | .2330 |
| FULL | safety | .5639 | .4981 | .1678 | .7440 | .2330 |
| INV | balanced | .6019 | .4755 | .1345 | .7772 | .2408 |
| INV | safety | .5809 | .5321 | .1587 | .7772 | .2408 |
| RA-HARD | balanced | .5915 | .4038 | .1023 | .7766 | .2738 |
| RA-HARD | safety | .6025 | .4906 | .1218 | .7766 | .2738 |
| Relative-Group | balanced | .5848 | .4830 | .1015 | .8018 | .2696 |
| Relative-Group | safety | .5782 | .6075 | .1535 | .8018 | .2696 |
| Relative-Group | robust | .5985 | .6038 | .1357 | .8018 | .2696 |

Safety is the original inner constrained policy, not proof of safety. For like-policy balanced comparison vs FULL, Relative-Group recall +3.02 percentage points, FAR -3.49 points, macro-F1 +.00645; AUROC +.05778 and AP +.03666 are threshold-independent at the final decision-policy level. In robust mode vs FULL safety, recall +10.57 points, FAR -3.21 points; different decision policy, not a pure architectural effect. INV balanced has higher F1, RA-HARD has higher AP. Relative-Group robust: TP=160, FN=105, FP=342, TN=2179, precision=.3187. D5: 0/32 drowsy-associated cases detected; highest driver FAR=24.41% (D3); worst driver recall=0. Within-segment positive-count-weighted AUROC=.5612 on 9 eligible segments with >=10 positive/negative windows; pooled AUROC=.8018. False alarm episodes ~3.75/h (contiguous alert episodes with minority weak-positive windows; 7.739 monitored hours). Not clinical false alert frequency.

Model-selection decision: retain Relative-Group/robust for exploratory trade-off, not because it dominates all metrics. The v3 feature-stability, confidence weighting, context, and ranking variants did not outperform it jointly; v3 strict10 achieves FAR .0976 with recall .4830. See all archived negative experiments. No claimed superiority from cherry-picking the robust operating point.

## Statistical interpretation
The paired bootstrap resamples six driver clusters (2,000 draws; fixed seed 42); each draw uses identical driver multiplicities in both models. See results/paired_cluster_bootstrap.csv for 95% percentile intervals, including same-policy comparisons, and explicit unmatched robust-vs-safety comparisons. These are exploratory descriptive intervals: only six clusters, overlapping model training sets, reused development dataset, multiple comparisons without adjustment. Do not report them as confirmatory hypothesis tests. Precision/AP complement AUROC in this imbalanced setting [5].

## Scope and limitations to state in manuscript
1. No independent sleepiness ground truth or external data.
2. Six drivers, vehicle/mounting/road type may be confounded; driver D5 failure is material.
3. Overlapping windows and exploratory use of all outer folds.
4. Actual timestamps for derivatives but no uniform resampling; only additive offset tests, not arbitrary orientations.
5. The final candidate is not a sensor health detector nor a production-ready warning system; no safety claim.
6. No cross-paper leaderboard: dataset label definition, splits and window protocols differ. No exhaustive novelty review; related work [1–5] is methodological grounding, not proof that the exact feature combination is new.
7. No independent confirmation of improvement, and several preselected aspirational targets not met.

## References
[1] E. Romera, L. M. Bergasa, R. Arroyo, “Need data for driver behaviour analysis? Presenting the public UAH-DriveSet,” IEEE ITSC, 2016, pp. 387–392. https://doi.org/10.1109/ITSC.2016.7795584
[2] K. Saleh, M. Hossny, S. Nahavandi, “Driving behavior classification based on sensor data fusion using LSTM recurrent neural networks,” IEEE ITSC, 2017. https://doi.org/10.1109/ITSC.2017.8317835
[3] S. Kapoor, A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” Patterns 4(9), 100804, 2023. https://doi.org/10.1016/j.patter.2023.100804
[4] I. Gulrajani, D. Lopez-Paz, “In Search of Lost Domain Generalization,” ICLR 2021. https://openreview.net/forum?id=lQdXeXDoWtI
[5] T. Saito, M. Rehmsmeier, “The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets,” PLOS ONE 10(3), e0118432, 2015. https://doi.org/10.1371/journal.pone.0118432
