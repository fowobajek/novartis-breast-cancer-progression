# Novartis · Breast Cancer Progression Prediction

**Can measurements through Day 99 help rank which patients will experience progression earlier?** This competition evaluates a ranking within each study population. For a comparable pair, the patient who experiences the earlier event should receive the higher risk score.

[Competition](https://www.kaggle.com/competitions/novartis-breastcancer/overview) · [Public leaderboard](https://www.kaggle.com/competitions/novartis-breastcancer/leaderboard) · [Rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)

## Public results

| Submitted notebook | Public C-index |
|---|---:|
| Version 2 | 0.68 |
| **Version 4** | **0.69** |
| Version 7 | 0.68 |

Kaggle displayed these scores on 1 January 2027. Version 4 remains the strongest public entry. Scoring is ongoing and final private results are pending.

[Validation details](Validation.md) · [Public results as CSV](public-scores.csv)\n\n## What changed

I combined regularized survival models and pairwise ranking with a kernel model that compares patients using information available by the prediction cutoff. Version 4 added treatment timing and follow-up weighting. Version 7 focused interactions on treatment history, disease grade and early changes in clinical measurements.

On the same 300 registry validation folds, the mean C-index rose from 0.67503 for Version 6 to 0.68014 for Version 7. The repeated folds use the same patients. Version 6 was evaluated locally and never submitted for leaderboard scoring.

## Why the scores tell different stories

Kaggle gives equal weight to concordance in clinical trial and registry patients. Local validation can measure only registry performance. The public leaderboard also uses a subset of the hidden test set. Better within-registry rankings therefore do not guarantee a better competition score. The available results cannot isolate which group accounts for the difference.

The project is a competition exercise with no clinical use. The notebook, competition data, fitted models and patient-level predictions remain private.

[All three projects](https://fowobajek.github.io/kaggle/)
