# Kaggle Playground Series S3E13 — Disease Diagnosis Prediction

Solution for the [Kaggle Playground Series Season 3, Episode 13](https://www.kaggle.com/competitions/playground-series-s3e13) competition: multi-class classification of 16 infectious diseases from 64 binary symptom indicators.

## Problem

Given a patient's symptoms (64 binary features), predict which of 16 infectious diseases they have.

**Target classes:** Malaria, Dengue, Zika, Chikungunya, Yellow Fever, West Nile fever, Rift Valley fever, Lyme disease, Tungiasis, Japanese encephalitis, Plague, and others.

## Data

| File | Description |
|------|-------------|
| `train.csv` | 707 labeled training samples (64 symptoms + prognosis) |
| `trainn.csv` | 252 additional training samples |
| `test.csv` | 303 unlabeled test samples |
| `sample_submission.csv` | Submission format template |
| `final.csv` | Final model predictions (top-3 classes per sample) |

Data is sourced from the Kaggle competition. Download via the [Kaggle API](https://github.com/Kaggle/kaggle-api):

```bash
kaggle competitions download -c playground-series-s3e13
```

## Approach

See `model.ipynb` for the full pipeline:

1. **Data prep** — combine `train.csv` + `trainn.csv` (960 total samples), label-encode targets, 80/20 split
2. **Baseline benchmarking** — Random Forest, SVC, Logistic Regression, KNN, XGBoost, LightGBM, CatBoost
3. **Hyperparameter tuning** — GridSearchCV / RandomizedSearchCV with RepeatedStratifiedKFold (5 splits, 10 repeats)
4. **Ensemble** — Stacking classifier (RF + LightGBM + SVC base learners, LightGBM final estimator)
5. **Output** — Top-3 disease predictions per test sample saved to `final.csv`

## Results

| Model | CV Accuracy | Test Accuracy |
|-------|-------------|---------------|
| Random Forest (tuned) | 39.8% | 38.0% |
| Stacking Classifier | — | 39.6% |

## Requirements

```
scikit-learn
xgboost
lightgbm
catboost
pandas
numpy
```
