# Novartis · Breast Cancer Progression Prediction

**Can measurements through Day 99 help rank which patients will experience progression earlier?** This competition evaluates a ranking within each study population. For a comparable pair, the patient who experiences the earlier event should receive the higher risk score.

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer/overview) · [Public leaderboard](https://www.kaggle.com/competitions/novartis-breastcancer/leaderboard) · [Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)

## Version 12 · Shared-weight ensemble

[Run the models](version12/README.md) · [Python implementation](version12/model.py) · [Validation](Validation.md) · [Public results as CSV](public-scores.csv)

**Kaggle scored Version 12 at 0.69.** Its registry C-index was 0.70449 across 120 validation folds and 0.70077 across 48 additional splits. Kaggle evaluates the registry and clinical trial separately, then gives them equal weight. The available training labels cover only the registry.

The trial branch retains Version 4. The registry branch uses 31 risk scores. Five learners share a weight at each of two scales, reducing the number of fitted coefficients from 60 to 52. This lets the model use their common signal when the treatment-sequence score puts two people close together.

## Scored entries

| Kaggle notebook | Main change | Public C-index |
|---|---|---:|
| 2 | Study-specific ranking | 0.68 |
| 4 | Treatment timing and follow-up weighting | **0.69** |
| 7 | Treatment history and early measurements | 0.68 |
| 9 | Ranked Cox ensemble | 0.68 |
| 10 | Treatment pairs with complete setting information | **0.69** |
| 12 | Shared coefficients across five model families | **0.69** |

Kaggle displayed these scores to two decimal places. At 05:28 UTC on 2 January 2027, the team ranked 4,241 of 5,455, unchanged by the latest submission. The final private leaderboard is pending.

## Earlier comparisons

I combined regularized survival models and pairwise ranking with a kernel model that compares patients using information available by the prediction cutoff. Version 4 added treatment timing and follow-up weighting. Version 7 focused interactions on treatment history, disease grade and early changes in clinical measurements.

On the same 300 registry validation folds, the mean C-index rose from 0.67503 for Version 6 to 0.68014 for Version 7. The repeated folds use the same patients. Version 6 was evaluated locally and never submitted for leaderboard scoring.

## Why the scores tell different stories

Kaggle gives equal weight to concordance in clinical trial and registry patients. Local validation can measure only registry performance. The public leaderboard also uses a subset of the hidden test set. Better within-registry rankings therefore do not guarantee a better competition score. The available results cannot isolate which group accounts for the difference.

## Scope and privacy

This project is for the Kaggle competition only. It has no clinical use. The public source trains the models from authorized inputs. Competition data, fitted parameters, individual predictions and the scored Kaggle notebook remain private.

[All three projects](https://fowobajek.github.io/kaggle/)
