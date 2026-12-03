# Tata Play Subscriber Retention & Support Copilot

## Project Overview

The Tata Play Subscriber Retention & Support Copilot is a data-driven project designed to analyze subscriber behaviour, recharge patterns, revenue performance, and customer support data.

The project establishes a data foundation for subscriber retention analysis and support automation.

## Project Objectives

- Audit and clean raw subscriber and recharge data.
- Build a structured SQLite database.
- Analyze revenue by subscription plan.
- Identify subscribers without successful recharges.
- Rank subscribers by revenue within each city using SQL window functions.
- Calculate running recharge totals for individual subscribers.

## Technology Stack

- Python 3.11
- Pandas
- SQLite
- SQL
- Git and GitHub
- VS Code

## Project Structure

```text
tata-play-retention-copilot/
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
├── sql/
│   └── queries.sql
├── audit_raw.py
├── clean_data.py
├── build_database.py
├── generate_data.py
├── mock_llm.py
├── run_sql.py
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Vijay2147/tata-play-retention-copilot.git
cd tata-play-retention-copilot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install pandas
```

## Data Pipeline

Run the following scripts in order:

```bash
python generate_data.py
python audit_raw.py
python clean_data.py
python build_database.py
```

## SQL Analysis

The project includes four core SQL analyses:

1. Revenue by subscription plan.
2. Subscribers who have never successfully recharged.
3. Subscriber revenue ranking within each city using window functions.
4. Running recharge total for subscriber TP00010.

Validation note: The city-level revenue ranking matches the project reference for six cities. Kolkata has two subscribers tied at rank 1 in the generated database, whereas the project reference expects three. The SQL ranking logic and recharge records for the two top-ranked Kolkata subscribers were checked. The actual result has been retained without modification rather than forcing the expected reference count.

## Database

The SQLite database is generated at:

```text
data/tataplay.db
```

Run SQL queries using:

```bash
python run_sql.py
```

## Part B — Churn Prediction

### Task 1: Problem Framing

| Framing question | Answer |
|---|---|
| What decision does the prediction drive? | Identify subscribers likely to cancel in April 2026 so the retention desk can intervene before cancellation. |
| Who acts, and what do they do differently? | The retention desk uses churn predictions to prioritise at-risk subscribers for proactive support and retention offers. |
| What is the exact target column? | `churned` |
| Is the target numeric, categorical, or absent? | Binary classification target: `1` = churned, `0` = not churned. The stored data type is integer (`int64`). |
| What does a wrong prediction cost? | A missed churner costs ₹1,200 in lost revenue. An unnecessary retention offer to a subscriber who would have stayed costs ₹300. |

**Prediction date:** 31 March 2026  
**Prediction period:** April 2026  
**Class balance:** 514 churned subscribers out of 2,400 (21.42%), according to the assignment reference.

## Part B – Churn Prediction You Can Trust

### 1. Project Objective

The objective of Part B is to build a machine learning model that predicts which Tata Play subscribers are likely to cancel their subscriptions in April 2026.

The model uses subscriber information available up to **31 March 2026** to identify customers at risk of churn.

The retention team can use these predictions to prioritise proactive customer support and retention offers.

**Business Problem:** Predict subscriber churn early enough to take preventive action.

**Machine Learning Problem:** Binary Classification.

**Target Variable:** `churned`

- `1` = Subscriber churned
- `0` = Subscriber did not churn

**Business Costs:**

- False Negative: ₹1,200 (missed churner)
- False Positive: ₹300 (unnecessary retention offer)

### 2. Dataset Overview

The modelling dataset was created by combining subscriber information with recharge transaction history.

| Dataset information | Value |
|---|---:|
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Non-churned subscribers | 1,886 |
| Churn rate | 21.42% |
| Modelling table columns | 20 |
| Training records | 1,440 |
| Validation records | 480 |
| Test records | 480 |

**Target distribution:**

- Churned: 514 (21.42%)
- Not churned: 1,886 (78.58%)

### 3. Feature Engineering

Recharge transaction history was used to create three additional features.

| Feature | Description |
|---|---|
| `n_success_6m` | Number of successful recharges during the six-month feature window |
| `n_failed_6m` | Number of failed recharges during the six-month feature window |
| `recency_days` | Number of days since the last successful recharge |

**Feature window:** 1 October 2025 – 31 March 2026.

The modelling table contains 2,400 subscriber records and 20 columns.

There are 76 subscribers with no successful recharge during the feature window. Their `recency_days` values are missing because no successful recharge date exists.

### 4. Train, Validation and Test Split

The dataset was divided using stratified sampling to preserve the churn distribution.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,440 | 60% |
| Validation | 480 | 20% |
| Test | 480 | 20% |
| **Total** | **2,400** | **100%** |

**Random State:** 42

The training set was used for model fitting, the validation set for model comparison and threshold selection, and the test set for final evaluation.

### 5. Data Leakage Prevention

Two columns were excluded from model training because they contain information that would not be available at the prediction cutoff:

- `closure_request_logged`
- `next_cycle_recharge_inr`

The `subscriber_id` column was also excluded from model features because it is an identifier rather than a predictive subscriber characteristic.

The target variable `churned` was kept separate from the input features.

### 6. Data Preprocessing

A Scikit-learn preprocessing pipeline was implemented.

**Numerical features:**
- Missing values were filled using median imputation.
- Numerical features were retained without scaling for the Random Forest model.

**Categorical features:**
- Missing values were filled using the most frequent category.
- One-hot encoding was applied.
- `handle_unknown="ignore"` was used to handle previously unseen categories.

Preprocessing was fitted using training data only.

### 7. Model Development

Three modelling approaches were evaluated.

**Model 1 – Dummy Classifier**

A baseline model using the most frequent class was implemented.

Validation results:

| Metric | Score |
|---|---:|
| Accuracy | 78.54% |
| Precision | 0 |
| Recall | 0 |
| F1-score | 0 |

The baseline model failed to identify churners, demonstrating the need for a more useful classification model.

**Model 2 – Logistic Regression**

Logistic Regression was implemented with balanced class weights.

Validation results:

| Metric | Score |
|---|---:|
| Accuracy | 72.71% |
| Precision | 42.55% |
| Recall | 77.67% |
| F1-score | 0.5498 |
| ROC-AUC | 0.8339 |

**Model 3 – Random Forest**

A Random Forest classifier was implemented with 300 trees and balanced class weights.

Initial validation results:

| Metric | Score |
|---|---:|
| Accuracy | 81.04% |
| Precision | 54.69% |
| Recall | 67.96% |
| F1-score | 0.6061 |
| ROC-AUC | 0.8429 |

The initial model showed a substantial training-validation performance gap, indicating overfitting.

### 8. Hyperparameter Tuning

GridSearchCV with StratifiedKFold cross-validation was used to tune the Random Forest model.

**Cross-validation configuration:**
- Number of folds: 5
- Scoring metric: F1-score
- Parameter combinations tested: 24
- Total model fits: 120

**Best hyperparameters:**

| Parameter | Selected value |
|---|---:|
| `n_estimators` | 300 |
| `max_depth` | 10 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 5 |
| `class_weight` | balanced |
| `random_state` | 42 |

**Best cross-validation F1-score:** 0.6056

Tuning reduced the training-validation performance gap and improved validation recall.

### 9. Business-Cost-Based Threshold Selection

The default classification threshold was not automatically assumed to be optimal.

Different probability thresholds were evaluated using validation data and the business cost formula.

**Business cost formula:**

Total Cost = (False Negatives × ₹1,200) + (False Positives × ₹300)

The threshold producing the lowest cost among the tested values was selected.

**Selected threshold: 0.50**

Validation results:

| Metric | Value |
|---|---:|
| True Positives | 77 |
| False Positives | 75 |
| True Negatives | 302 |
| False Negatives | 26 |
| Missed churner cost | ₹31,200 |
| Unnecessary offer cost | ₹22,500 |
| **Total validation cost** | **₹53,700** |

The selected threshold was carried forward unchanged for final test evaluation.

### 10. Final Test Set Evaluation

The tuned Random Forest model was evaluated on the untouched test set using the selected threshold of 0.50.

**Test performance:**

| Metric | Result |
|---|---:|
| Accuracy | 77.92% |
| Precision | 49.06% |
| Recall | 75.73% |
| F1-score | 0.5954 |
| ROC-AUC | 0.8599 |

**Test confusion matrix:**

| | Predicted Non-Churn | Predicted Churn |
|---|---:|---:|
| Actual Non-Churn | 296 | 81 |
| Actual Churn | 25 | 78 |

**Test business cost:**

| Cost component | Calculation | Amount |
|---|---|---:|
| Missed churners | 25 × ₹1,200 | ₹30,000 |
| Unnecessary offers | 81 × ₹300 | ₹24,300 |
| **Total** | | **₹54,300** |

The model identified 78 of the 103 actual churners in the test set.

### 11. Model Explainability – Feature Importance

Random Forest feature importance was used to identify the most influential predictive features.

**Top 10 important features:**

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `support_calls_90d` | 24.10% |
| 2 | `tenure_months` | 8.88% |
| 3 | `n_success_6m` | 8.36% |
| 4 | `recency_days` | 7.51% |
| 5 | `hours_watched_per_week` | 6.46% |
| 6 | `hd_hours_per_week` | 5.72% |
| 7 | `auto_renew_No` | 5.02% |
| 8 | `sports_hours_per_week` | 5.01% |
| 9 | `auto_renew_Yes` | 4.97% |
| 10 | `age` | 3.97% |

**Key Finding:**

`support_calls_90d` was the most important feature, with an importance score of approximately 24.10%.

This indicates that recent customer-support activity is a particularly useful predictive signal for identifying subscribers at risk of churn.

Feature importance represents predictive contribution and does not establish causation.

### 12. Model Persistence

The complete preprocessing and Random Forest pipeline was saved using Joblib.

**Saved model:**

`data/tata_play_churn_model.joblib`

The saved pipeline includes:
- Numerical imputation
- Categorical imputation
- One-hot encoding
- Trained Random Forest classifier

The saved model can be loaded and reused without rebuilding the preprocessing pipeline or retraining the classifier.

### 13. Subscriber Scoring

The saved model was loaded to generate churn probabilities for all 2,400 subscribers.

The selected threshold of 0.50 was used to assign risk categories.

**Subscriber scoring results:**

| Risk category | Subscribers |
|---|---:|
| High Risk (probability ≥ 0.50) | 753 |
| Low Risk (probability < 0.50) | 1,647 |
| **Total scored** | **2,400** |

**Prediction output file:**

`data/clean/subscriber_churn_predictions.csv`

The output contains:

- `subscriber_id`
- `churn_probability`
- `predicted_churn`
- `risk_category`

Subscribers are sorted by predicted churn probability in descending order, allowing the retention team to prioritise high-risk customers.

These predictions are risk estimates, not confirmed future cancellations.

### 14. Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Joblib
- SQLite
- VS Code
- Git and GitHub

### 15. Part B Project Files

| File | Purpose |
|---|---|
| `build_model_table.py` | Builds the modelling dataset |
| `split_data.py` | Creates train, validation and test datasets |
| `check_leakage.py` | Checks potential data leakage |
| `prepare_features.py` | Prepares model features |
| `inspect_features.py` | Inspects feature types and missing values |
| `preprocess_data.py` | Implements preprocessing |
| `train_baseline.py` | Builds the baseline classifier |
| `train_logistic.py` | Trains Logistic Regression |
| `train_random_forest.py` | Trains the initial Random Forest |
| `tune_random_forest.py` | Performs hyperparameter tuning |
| `evaluate_tuned_rf.py` | Evaluates the tuned Random Forest |
| `threshold_analysis.py` | Selects a threshold using business cost |
| `final_test_evaluation.py` | Evaluates the final model on test data |
| `feature_importance.py` | Analyses model feature importance |
| `save_model.py` | Saves the trained model |
| `score_subscribers.py` | Generates subscriber churn predictions |

### 16. Part B Conclusion

A complete churn prediction pipeline was developed for Tata Play subscribers.

The project included feature engineering, stratified data splitting, leakage prevention, preprocessing, baseline comparison, model development, cross-validation, hyperparameter tuning, business-cost-based threshold selection, final test evaluation, model explainability, model persistence and subscriber scoring.

The tuned Random Forest achieved a test ROC-AUC of 0.8599 and a test recall of 75.73%.

The final model identified 753 high-risk subscribers out of 2,400 scored subscribers.

These predictions provide a starting point for a proactive subscriber retention strategy, helping the retention team prioritise customer support and retention interventions.

**Part B Status: Completed**

## Project Status

- [x] Raw data audit
- [x] Data cleaning and normalization
- [x] SQLite database creation
- [x] Four core SQL analyses
- [ ] Support Copilot implementation
- [ ] Retention workflow and evaluation
- [ ] Final project validation

## Author

Vijay Pothala