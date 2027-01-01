# What the validation measures

[Project overview](README.md) · [Competition metric](https://www.kaggle.com/competitions/novartis-breastcancer/overview)

## Comparing two models on identical splits

The model ranks earlier progression using observations through Day 99. A higher score means a higher predicted risk. The C-index counts how often a comparable pair is ordered correctly, with half credit for a tied prediction. An earlier censoring time alone cannot identify who progressed first.

Each validation fold holds out complete registry patients. The training fold determines preprocessing, the survival targets and the weights for incomplete follow-up. I used the same splits to compare both versions and checked concordance against lifelines.

| Registry validation | Version 6 | Version 7 | Change |
|---|---:|---:|---:|
| 250 previous folds | 0.675156 | 0.680294 | +0.005138 |
| 50 additional folds | 0.674409 | 0.679358 | +0.004949 |
| All 300 folds | 0.675031 | 0.680138 | +0.005107 |

Version 7 ranked patients more accurately in 237 of the 300 folds. Although all 60 five-fold averages improved, repeat splits reuse patients. They do not represent 60 independent studies.

## Checks on the improvement

- **Model selection.** Four inner folds selected among 13 candidate models for each of five outer training sets. The selected model averaged 0.67520 on the outer folds, compared with 0.66968 for Version 6. The candidate family had already been explored on this registry.
- **Uncertainty.** Averaging each patient's held-out predictions over the additional repetitions gave a pooled change of +0.00569. A paired patient bootstrap with 3,000 resamples gave a 95% interval of +0.00080 to +0.01098. Predictions stayed fixed, so the interval excludes uncertainty from model selection and refitting.
- **Negative control.** Six analyses with shuffled outcomes averaged 0.49802. Separate tests checked the prediction cutoff, tied times, missing tables and changes in input order.
- **Transfer.** Version 7 improved four of six tests that held out entire groups. It performed slightly worse in younger patients and those without prior medication records. All these tests use the registry population.

## Interpreting the leaderboard

The public test score gives equal weight to within-study concordance in two populations. The registry comparisons above cannot estimate that average directly. Version 7 scored 0.68, below Version 4 at 0.69. Version 6 has no public score. The observed difference does not identify which study contributed to the decline.

This repository contains aggregate project results only. The competition data and implementation remain private. The models have no clinical use.
