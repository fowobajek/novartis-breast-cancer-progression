# Version 12 | Training and prediction

[Project](../README.md) · [Source](model.py) · [Command line](predict.py) · [Validation context](../Validation.md)

Kaggle marked notebook 12 successful on 2 January 2027. Its public C-index was **0.69**. The local **0.70449** is the average across 120 registry folds. This code fits the submitted prediction model from scratch. Repeating the separate cross-validation study or scoring the hidden leaderboard requires a different workflow.

## Run locally

1. Join the [competition](https://www.kaggle.com/competitions/novartis-breastcancer) and obtain the [official files](https://www.kaggle.com/competitions/novartis-breastcancer/data) under its [rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules). Keep the original folder structure. Use a private folder with train.csv, test.csv, sample_submission.csv and the two directories train/ and test/.
2. Use Python 3.12 and a fresh environment. The local check used the versions in [requirements.txt](requirements.txt) and a CPU. XGBoost and LightGBM require a compatible OpenMP runtime.
3. From the repository root, run the commands below. Set the input path to your authorized copy. Keep the output private.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r version12/requirements.txt
python version12/test_version12.py
python version12/predict.py --data /path/to/novartis-breastcancer --output private/submission.csv
~~~

The runner requires a new output path and checks unique identifiers, template order, finite predictions and file readback. The output columns are USUBJID and prediction. It makes no submission. Kaggle reruns eligible competition notebooks on its hidden data.

## How the models work together

| Stage | Implementation | Purpose |
|---|---|---|
| Time cutoff and inputs | [read](model.py#L33), [read_inputs](model.py#L4611) | Restrict observations to Day 99 and summarize visits and prior treatments. |
| Trial branch | [design_v4](model.py#L2840), [improved](model.py#L2846) | Preserve the earlier trial ranking. |
| Registry reference | [trained_sequence](model.py#L4872) | Use treatment sequences as the starting order. |
| Other registry inputs | [registry_tiers](model.py#L3367), [fit_diverse_tiers](model.py#L4641) | Combine seven earlier scores, five diverse learners and eighteen scores from nine feature sets with Cox or pairwise losses. |
| Shared weights | [vote_basis](model.py#L4900), [vote_stack](model.py#L4988) | Fit a regularized pairwise loss with a common coefficient for five models at each scale. |
| Final predictions | [vote_tiers](model.py#L5053), [fit_diverse_root](model.py#L4702) | Average pairwise comparisons against the reference set and restore template order. |

Four inner folds produce registry scores for patients excluded from the corresponding fits. Training pairs come from the same held-out fold. The pairwise loss gives more weight to pairs where the reference is uncertain. Two smooth transformations measure disagreement at widths 0.15 and 0.90. The selected rule is **vote31_shared**.

The five learners with shared coefficients are [CatBoost Cox](model.py#L4200), [XGBoost accelerated failure time](model.py#L4219), [LightGBM ranking](model.py#L4272), [ExtraTrees](model.py#L4333) and a [neural hazard model](model.py#L4346). They are trained during the run. There are no downloadable fitted weights.

## Verification and limits

The model definitions match the executable definitions in the scored notebook. The command-line wrapper replaces the notebook's input discovery and file-writing cell. On the six visible synthetic examples, the local command produced a byte-identical CSV to the local notebook. All 15 pair orderings agreed with the saved Kaggle run. The largest absolute difference in example scores across environments was 0.00208.

These checks establish execution and output consistency on the visible examples. They cannot reproduce a hidden leaderboard score. The public release contains no original records, patient-level predictions, trained models or account credentials. Competition research only. No clinical use.
