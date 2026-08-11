# Breast Cancer Detection

Predicting whether a breast tumor is malignant(m) or benign(b) using the [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) dataset, computed from digitized images of fine needle aspirates (FNA) of breast masses.

## Problem

Binary classification: given measurements of a cell nuclei sample, predict `diagnosis` (M = Malignant, B = Benign).

## Dataset

- Source: `data.csv`
- 569 samples, 30 numeric features (radius, texture, perimeter, area, smoothness, etc., each reported as a mean, standard error, and "worst" value)
- Class distribution: 357 benign / 212 malignant — moderately imbalanced
- `id` and the empty `Unnamed: 32` column are dropped before training
- Split randomly (not time-based, since these are independent patient samples, not a time series):
  - Train: 64%
  - Validation: 16%
  - Test: 20%

## Approach

1. **Train/validation/test split**, 64/16/20, via two sequential 80/20 splits (`random_state=42`)
2. **Preprocessing**, fit only on the training set and then applied to validation/test to avoid leakage:
   - Numeric columns: Min-Max scaling
   - Categorical columns: one-hot encoding (unknown categories ignored) — none present in this dataset, but included for robustness
   - Combined with `ColumnTransformer` and `Pipeline`
3. **Model**: `LogisticRegression` (newton-cg solver, max_iter=100, tol=1e-5)

## Results

| Split      | Accuracy |
|------------|----------|
| Train      | 97.3%    |
| Validation | 94.5%    |
| Test       | 97.4%    |

Train, validation, and test accuracy are close to each other, suggesting the model generalizes well and isn't overfitting. Note that accuracy alone can be a bit optimistic here given the class imbalance (63% benign) — see "Possible next steps" below.

## Project structure

```
.
├── bcan.py           # main training and prediction script
├── requirements.txt
└── README.md
```

## How to run

1. Download `data.csv` from Kaggle and update the file path in `bcan.py` (currently a local Windows path — update this to a relative path, e.g. `data/data.csv`, before running).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the script:
   ```
   python bcan.py
   ```

The script also runs a single-patient prediction using an example record hardcoded at the bottom of the file — replace this with your own sample to try it out.

## Possible next steps

- Build a simple interface (e.g. Streamlit or Flask form) so users don't have to enter all 30 feature values by hand
- Train on a larger, more diverse dataset than this single-source 569-sample set, to improve generalization
- Try other models (Random Forest, SVM, XGBoost) for comparison
- Add precision/recall/F1/confusion matrix, since accuracy alone can be misleading on imbalanced classes and false negatives are especially costly in a diagnostic setting
- Hyperparameter tuning with cross-validation instead of a single train/val split
- Feature importance / coefficient analysis to see which measurements drive predictions
- Save the trained model and preprocessor (e.g. with `joblib`) instead of retraining on every run

## Disclaimer

This project is for educational and portfolio purposes only. It is not a medical device and should not be used for actual clinical diagnosis or treatment decisions.
