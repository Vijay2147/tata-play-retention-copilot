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

## Part C – Segments, Spend Model and Revenue at Risk

**Marks: 18**

### Objective

Part C focuses on customer segmentation, subscriber spend prediction, and revenue-at-risk analysis. The objective is to identify meaningful subscriber groups, understand relationships between viewing and spending behaviour, predict future recharge amounts, and prioritize subscribers for retention interventions.

---

### Task 1 – K-Means Customer Segmentation

**Objective:** Identify meaningful subscriber segments using K-Means clustering.

#### Features selected

Three features were selected for clustering:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

#### Methodology

1. Loaded the cleaned subscriber dataset.
2. Selected the three clustering features.
3. Standardized the features using `StandardScaler`.
4. Applied K-Means clustering for K values from 2 to 8.
5. Used `n_init=10` and `random_state=42`.
6. Compared inertia and silhouette scores to evaluate the clustering results.

#### K-Means comparison

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

**Final selection: K = 4**

Although K=2 achieved the highest silhouette score, K=4 was selected for business interpretability and alignment with the assignment's reference segmentation.

---

### Task 2 – Segment Profiling and Business Interpretation

**Objective:** Profile the four customer segments, assign meaningful business names, and assign a new subscriber to the nearest segment.

#### Segment profiles

| Segment ID | Segment Name | Subscribers | Avg. Tenure (Months) | Avg. Weekly Viewing Hours | Avg. Monthly Recharge (₹) | Churn Rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Low-Spend Established | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Mid-Spend Loyal | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% |

#### Business interpretation and retention strategies

**Segment 0 – Low-Spend Established**

- 593 subscribers.
- Longer average tenure but relatively low weekly viewing hours and recharge value.
- Churn rate: 22.43%.
- Recommended action: Introduce affordable plan upgrades, relevant content recommendations, and engagement campaigns.

**Segment 1 – Mid-Spend Loyal**

- 543 subscribers.
- High average tenure and moderate viewing engagement.
- Churn rate: 13.44%.
- Recommended action: Encourage loyalty through renewal benefits, personalized offers, and relevant add-on packages.

**Segment 2 – Premium**

- 480 subscribers.
- Highest average monthly recharge and highest weekly viewing hours.
- Lowest churn rate: 10.63%.
- Recommended action: Protect high-value subscribers through premium support, personalized recommendations, and loyalty benefits.

**Segment 3 – At-Risk**

- 784 subscribers.
- Lowest average tenure and highest churn rate.
- Churn rate: 32.78%.
- Recommended action: Prioritize early engagement, onboarding assistance, service-quality follow-ups, and targeted retention offers.

#### New subscriber assignment

A hypothetical new subscriber was created with the following details:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | ₹520 |

The subscriber's standardized feature values were compared with the four K-Means cluster centroids using Euclidean distance.

| Segment ID | Distance |
|---:|---:|
| 0 | 1.71 |
| 1 | 2.09 |
| 2 | 3.12 |
| 3 | 0.15 |

**Assignment result: Segment 3 – At-Risk**

The manually calculated nearest-centroid assignment matched the result from `KMeans.predict()`.

---

### Task 3 – Correlation Analysis and Spend Prediction

#### Task 3(a) – Correlation and Multicollinearity

**Objective:** Understand relationships between viewing behaviour and recharge amounts.

The following five features were analysed using Pearson correlation:

- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `monthly_recharge_inr`

#### Important correlation results

| Feature Pair | Correlation |
|---|---:|
| Hours – HD Hours | 0.979 |
| Hours – Sports Hours | 0.947 |
| Hours – Channels Watched | 0.938 |
| Hours – Monthly Recharge | 0.726 |
| HD Hours – Sports Hours | 0.927 |
| HD Hours – Channels Watched | 0.921 |
| HD Hours – Monthly Recharge | 0.706 |
| Sports Hours – Channels Watched | 0.891 |
| Sports Hours – Monthly Recharge | 0.688 |
| Channels Watched – Monthly Recharge | 0.678 |

**Observation:**

Viewing-related features show strong positive correlations. This indicates potential multicollinearity among predictors, which can affect the stability and interpretation of regression coefficients.

Ridge and Lasso regularization were therefore evaluated to understand their effect on model performance and coefficient stability.

#### Task 3(b) – Future Recharge Prediction

**Objective:** Predict `next_cycle_recharge_inr` for subscribers who have not churned.

#### Dataset preparation

- Used subscribers with `churned = 0`.
- Target variable: `next_cycle_recharge_inr`.
- Total eligible records: 1,886.
- Training records: 1,508.
- Testing records: 378.
- Train-test split: 80/20.
- Random state: 42.

#### Predictors used

1. `monthly_recharge_inr`
2. `tenure_months`
3. `hours_watched_per_week`
4. `hd_hours_per_week`
5. `sports_hours_per_week`
6. `channels_watched`
7. `support_calls_90d`

#### Models evaluated

- Linear Regression
- Ridge Regression
- Lasso Regression

StandardScaler was used in the regression pipelines. Ridge and Lasso alpha values were selected using five-fold GridSearchCV with R² scoring.

#### Model performance

| Model | R² Score | MAE (₹) | RMSE (₹) |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.993 | 20.11 | 24.65 |

#### Hyperparameter tuning

| Model | Best Alpha | Cross-Validation R² |
|---|---:|---:|
| Ridge | 0.01 | 0.9941 |
| Lasso | 0.10 | 0.9941 |

**Lasso feature selection:**

Lasso reduced the following coefficients to zero:

- `tenure_months`
- `hours_watched_per_week`
- `channels_watched`

This demonstrates how L1 regularization can perform feature selection by shrinking less useful coefficients to zero.

#### Task 3(c) and Task 3(d) – Coefficient Stability Experiment

**Objective:** Compare coefficient stability between Linear Regression and Ridge Regression when training data changes.

The experiment used five different random 80% subsamples of the training data. The coefficient for `hours_watched_per_week` was recorded for each experiment.

Ridge Regression used alpha = 30 for this stability experiment.

| Experiment | Linear Regression Coefficient | Ridge Regression Coefficient |
|---:|---:|---:|
| 1 | -5.7315 | 13.2598 |
| 2 | -1.7122 | 15.5537 |
| 3 | -4.8386 | 13.5812 |
| 4 | -7.7364 | 13.0237 |
| 5 | -4.7335 | 13.7861 |

#### Coefficient standard deviation

| Model | Coefficient Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression | 0.8955 |

**Observation:**

Ridge Regression produced a lower coefficient standard deviation than Linear Regression.

This indicates that Ridge regularization improves coefficient stability when predictors are correlated and training samples vary.

---

### Task 4 – Revenue at Risk and Retention Priority

**Objective:** Identify subscribers with the highest potential revenue at risk and create a prioritized retention list.

#### Methodology

1. Loaded the Part B churn predictions.
2. Loaded the Part B test subscriber dataset.
3. Rebuilt the Ridge spend prediction pipeline using non-churned subscribers.
4. Predicted the next-cycle recharge amount for the 480 test subscribers.
5. Joined predicted recharge amounts with churn probabilities using `subscriber_id`.
6. Joined segment names from the K-Means segmentation output.
7. Calculated revenue at risk for each subscriber.

#### Revenue-at-risk formula

`Revenue at Risk = Churn Probability × Predicted Next Recharge`

#### Top 15 retention priority subscribers

| Subscriber ID | Churn Probability | Predicted Next Recharge (₹) | Revenue at Risk (₹) | Segment | Actual Churn |
|---|---:|---:|---:|---|---:|
| TP02228 | 0.78 | 1,194.10 | 936.77 | Premium | 1 |
| TP00923 | 0.66 | 1,298.76 | 857.05 | Premium | 1 |
| TP02346 | 0.84 | 1,012.06 | 851.45 | Premium | 1 |
| TP00453 | 0.81 | 1,037.07 | 843.24 | At-Risk | 1 |
| TP00798 | 0.87 | 973.55 | 842.32 | Premium | 1 |
| TP01548 | 0.63 | 1,320.75 | 829.43 | Premium | 0 |
| TP00986 | 0.87 | 908.66 | 793.08 | At-Risk | 1 |
| TP01102 | 0.61 | 1,290.99 | 784.40 | Premium | 1 |
| TP01620 | 0.84 | 893.39 | 752.15 | At-Risk | 1 |
| TP00447 | 0.71 | 1,059.25 | 750.58 | At-Risk | 0 |
| TP00061 | 0.80 | 866.39 | 697.10 | At-Risk | 1 |
| TP02317 | 0.61 | 1,116.04 | 680.56 | Premium | 1 |
| TP01015 | 0.56 | 1,195.13 | 675.13 | Premium | 0 |
| TP00188 | 0.80 | 784.09 | 629.15 | Mid-Spend Loyal | 1 |
| TP00909 | 0.54 | 1,139.40 | 614.25 | Premium | 1 |

#### Revenue-at-risk summary

| Metric | Result |
|---|---:|
| Subscribers prioritized | 15 |
| Total revenue at risk | ₹11,536.66 |
| Subscribers who actually churned | 12 |
| Churned subscribers among top 15 | 80% |

**Business interpretation:**

The top 15 subscribers represent approximately ₹11,536.66 in potential revenue at risk. Twelve of these subscribers were recorded as churned in the dataset.

Premium subscribers appear prominently in the priority list because of their relatively high predicted recharge amounts. These subscribers should receive targeted retention attention despite the Premium segment's lower overall churn rate.

At-Risk subscribers should also be prioritized for early intervention because their segment has the highest observed churn rate.

**Evaluation limitation:** This is a retrospective analysis using the historical test dataset and its actual churn labels. The top-15 churn outcome is useful for evaluating the prioritization approach, but it should not be interpreted as proof of future retention performance. A live retention campaign would require prospective monitoring.

---

### Part C – Generated Deliverables

| File | Description |
|---|---|
| `cluster_subscribers.py` | Runs K-Means clustering for K=2 to K=8 |
| `profile_segments.py` | Profiles clusters, assigns business names, and assigns a new subscriber |
| `correlation_analysis.py` | Generates the Pearson correlation matrix |
| `spend_prediction.py` | Trains and evaluates Linear, Ridge, and Lasso Regression |
| `stability_experiment.py` | Compares coefficient stability |
| `revenue_at_risk.py` | Calculates revenue at risk and generates retention priorities |
| `outputs/kmeans_comparison.csv` | K-Means inertia and silhouette comparison |
| `outputs/segments.csv` | Subscriber segment assignments |
| `outputs/segment_profiles.csv` | Segment-level business profiles |
| `outputs/correlation_matrix.csv` | Pearson correlation matrix |
| `outputs/retention_priority.csv` | Top 15 subscribers ranked by revenue at risk |

**Part C Status: Completed**

All four Part C analytical tasks have been completed, and the required segment and retention priority output files have been generated.

## Part D – Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

### Task 1 – Reliable LLM Client

**Objective:** Build a reusable LLM client that supports the supplied offline mock API and an optional live API endpoint, with reliable error handling and retry behaviour.

#### Implementation

Created `llm_client.py` with the following function:

`call_llm(messages, temperature=0.0, max_tokens=300)`

Key capabilities:

- Constructs the required authorization headers and chat-completion request payload.
- Uses the supplied `mock_llm.py` by default.
- Supports an optional live endpoint using environment variables.
- Handles successful HTTP 200 responses and extracts assistant message content.
- Retries HTTP 429 rate-limit responses using exponential backoff.
- Does not retry HTTP 400, 401 or 404 responses.
- Detects `finish_reason = "length"` and raises a warning when the response is truncated.
- Uses a configurable request timeout.

#### Configuration

Default offline mode:

`LLM_MODE=mock`

Optional live mode:

- `LLM_MODE=live`
- `OPENROUTER_API_KEY` – API key for the live endpoint.
- `LLM_URL` – optional endpoint URL; defaults to the OpenRouter chat-completions endpoint.

The API key is read from an environment variable and is not stored in the source code.

#### Validation results

| Test | Expected Behaviour | Result |
|---|---|---|
| Basic request | Successful mock response | Passed |
| HTTP 401 | Raise error without retry | Passed |
| HTTP 404 | Raise error without retry | Passed |
| Token truncation | Generate warning for `finish_reason = length` | Passed |
| HTTP 429 | Retry with exponential backoff | Passed |
| 30-call validation | 30 successful responses using 33 total mock calls | Passed |

#### Demonstration 1 – Basic successful request

```python
import mock_llm
from llm_client import call_llm

mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello, how can you help me?"}
]

response = call_llm(messages)
print(response)
```

Expected output:

```text
I am a mock assistant. I can classify tickets, extract ticket fields, answer policy questions and write retention briefs.
```

#### Demonstration 2 – Rate-limit recovery

The mock API returns HTTP 429 on every ninth request. The client retries the request and successfully recovers.

Validation result:

```text
Successful responses: 30
Total mock calls: 33
Rate-limited responses recovered: 3
```

#### Demonstration 3 – Token truncation

A request with a small token limit triggers the truncation warning.

```python
response = call_llm(
    [{"role": "user", "content": "Hello"}],
    max_tokens=3
)

print(response)
```

Observed behaviour:

```text
RuntimeWarning: The model response was cut short because it reached the max_tokens limit.
Response: I am
```

#### Demonstration 4 – Live endpoint configuration

PowerShell environment configuration:

```powershell
$env:LLM_MODE = "live"
$env:OPENROUTER_API_KEY = "YOUR_API_KEY"
$env:LLM_URL = "https://openrouter.ai/api/v1/chat/completions"
```

The client uses `requests.post()` in live mode and sends the configured API key through the Authorization header.

Live API execution was not required for offline mock validation.

#### Task 1 Deliverables

- `llm_client.py` – reusable LLM client.
- `mock_llm.py` – supplied deterministic offline mock.
- `test_llm_errors.py` – test for HTTP 401 and HTTP 404 error handling.

**Task 1 status: Implementation and offline validation completed.**


### Task 2 – Few-Shot Ticket Classification (6 Marks)

**Objective:** Compare weak prompting, strong zero-shot prompting and few-shot prompting for classifying Tata Play customer support tickets.

#### Dataset Preparation

- Source: `data/raw/tickets.csv`
- Original tickets: 150
- Unreadable tickets containing `...`: 4
- Readable tickets evaluated: 146
- Few-shot examples: `data/raw/few_shot_examples.csv`
- Supplied examples: 13 across four categories.

The four classification labels are:
- `billing`
- `signal`
- `plan_change`
- `cancellation`

The four unreadable tickets were excluded from evaluation.

#### Prompting Experiments

Three prompt strategies were evaluated:

1. **Weak prompt:** A deliberately minimal system prompt without classification instructions or examples.
2. **Strong zero-shot prompt:** Clear role definition, category descriptions, classification rules and strict output-format instructions, without examples.
3. **Few-shot prompt:** The strong zero-shot instructions supplemented with all 13 supplied examples.

The implementation uses LangChain's `ChatPromptTemplate.from_messages`, a custom Python LLM function and `StrOutputParser()`.

The pipeline uses the LangChain pipe operator:

`prompt | call_model | StrOutputParser()`

The custom function converts LangChain messages into the format expected by `llm_client.py`. The supplied `mock_llm.py` was not modified.

#### Evaluation Results

| Experiment | Valid labels | Accuracy |
|---|---:|---:|
| Weak prompt | 0/146 | 0.00% |
| Strong zero-shot | 146/146 | 84.25% |
| Few-shot | 146/146 | 97.26% |

Each experiment made 164 mock API calls:
- 146 successful classification requests.
- 18 recovered rate-limit retries.

Few-shot prompting improved accuracy by 13.01 percentage points over strong zero-shot prompting.

#### Few-Shot Misclassification Analysis

Four tickets were misclassified:

| Ticket ID | Actual category | Predicted category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

These errors involve competing or contrasting intents. For example, T0110 and T0136 explicitly state that the customer does not want to cancel, while reporting a signal problem.

This demonstrates the importance of identifying the customer's primary intent and correctly interpreting negation.

#### Chain-of-Thought Prompting Discussion

Chain-of-thought prompting could help the classifier distinguish the customer's primary intent from secondary issues, especially when a ticket contains conflicting or negated requests. However, it is not necessary for this task because few-shot prompting already achieves 97.26% accuracy, and additional reasoning can increase token usage, latency and cost.

#### Output File

`outputs/ticket_classification.csv`

The CSV contains exactly four columns:

- `ticket_id`
- `true_category`
- `zero_shot`
- `few_shot`

Final evaluation: **146 readable tickets, 97.26% few-shot accuracy, and 100% valid few-shot labels.**

## Task 3 – Validated Structured Extraction with Retry and Graceful Failure (8 Marks)

### Objective
Extract structured information from all 150 support tickets using Pydantic validation, LangChain's `PydanticOutputParser`, and a retry mechanism. Invalid or unextractable tickets are sent for manual review rather than silently accepted.

### Pydantic Data Model
Created a `TicketRecord` model with the following fields:

- `subscriber_id`: Optional string
- `category`: Literal values — `billing`, `signal`, `plan_change`, `cancellation`, or `other`
- `urgency`: Integer constrained between 1 and 5
- `wants_refund`: Boolean

Pydantic validation tests confirmed that:
- The string `"3"` is converted to integer `3`.
- An urgency value of `9` is rejected.
- An unsupported category such as `"refund"` is rejected.

### Extraction Pipeline
- Used `PydanticOutputParser` to validate the LLM's structured JSON response.
- Included parser format instructions in the prompt using `.partial()`.
- Built the extraction pipeline using LangChain's pipe operator.
- On a parsing or validation failure, retried up to two additional times.
- Each retry included the previous invalid assistant response and a user message beginning with `VALIDATION ERROR:`.
- Tickets that remained invalid after both retries were assigned `manual_review`.
- Processed all 150 original tickets in their original order, including the four unreadable tickets.

### Results

| Metric | Result |
|---|---:|
| Total tickets processed | 150 |
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| First-attempt failures | 32 |
| Valid records | 146 |
| Records with `wants_refund = True` | 31 |
| Records with null `subscriber_id` | 75 |

### API Reliability Metrics

| Metric | Result |
|---|---:|
| Logical LLM requests | 186 |
| Total mock API calls | 209 |
| Recovered rate-limit responses | 23 |

The LLM client successfully recovered from all rate-limit responses encountered during this extraction run.

### Output File

Saved the structured extraction results to:

`outputs/ticket_extractions.jsonl`

Each JSONL record contains:
- `ticket_id`
- `status`
- `attempts`
- `record` — the validated structured extraction, or a null value for manual-review cases.

### Validation

Verified that the JSONL file contains exactly 150 records and valid JSON on every line.

Status distribution:
- `success`: 146
- `manual_review`: 4

The four unreadable tickets were retained for manual review rather than discarded.

### Conclusion

The extraction pipeline successfully produced 146 validated records and flagged four tickets for manual review. Pydantic validation, bounded retries, and graceful failure handling improved extraction reliability while preserving all original tickets.

## Part D – Task 4: RAG Policy Assistant

### Objective

Built a Retrieval-Augmented Generation (RAG) policy assistant that answers Tata Play subscriber questions using the five supplied policy documents. The assistant retrieves relevant policy context and generates answers grounded only in that context. It returns a fixed fallback response when the retrieved information is insufficient.

### Policy Knowledge Base

- Loaded all five policy documents from `data/policies/`.
- Split policy text into character-based chunks.
- Selected chunk size: **400 characters**.
- Chunk overlap: **60 characters**.
- Total chunks created: **13**.

| Policy document                | Chunks |
| ------------------------------ | -----: |
| cancellation_policy.txt        |      2 |
| plan_change_policy.txt         |      3 |
| recharge_and_refund_policy.txt |      3 |
| retention_offers_policy.txt    |      3 |
| technical_support_policy.txt   |      2 |
| **Total**                      | **13** |

### Embeddings and Vector Database

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimensions: **384**
- Vector database: ChromaDB
- Distance metric: cosine similarity
- Retrieval configuration: top-k = 3

The policy chunks were embedded and stored in an in-memory ChromaDB collection. For each question, the assistant generates a query embedding and retrieves the three most relevant policy chunks.

### Answer Generation and Grounding

The retrieved chunks are passed to the LLM with instructions to:

- Answer using only the supplied policy context.
- Avoid inventing policy rules, fees, amounts, or timelines.
- Return the exact fallback response when the context does not contain enough information.

Fallback response:

`I don't have enough information to answer that.`

A retrieval-distance threshold of **0.68** is used as an initial answerability gate. Questions whose top-1 distance exceeds this threshold receive the fallback without calling the LLM.

### Evaluation Results

Evaluated the assistant using all 16 questions in `data/raw/policy_eval.csv`.

| Evaluation metric                          | Result |
| ------------------------------------------ | -----: |
| Total evaluation questions                 |     16 |
| Answerable questions                       |     12 |
| Unanswerable questions                     |      4 |
| Top-1 retrieval hits                       |  12/12 |
| Top-3 retrieval hits                       |  12/12 |
| Grounded answers containing expected facts |  12/12 |
| Correct fallback responses                 |    4/4 |
| Missing answers                            |      0 |

The assistant correctly retrieved the expected policy document for all 12 answerable questions. All 12 generated answers contained the expected fact, and all four unsupported questions received the required fallback response.

### Chunk-Size Experiment

Compared the selected configuration with a smaller chunk configuration.

| Configuration               | Total chunks | Top-1 retrieval hits | Top-3 retrieval hits |
| --------------------------- | -----------: | -------------------: | -------------------: |
| 400 characters / 60 overlap |           13 |                12/12 |                12/12 |
| 200 characters / 30 overlap |           25 |                12/12 |                12/12 |

The smaller chunks did not improve retrieval accuracy on the supplied evaluation set. The 400/60 configuration was retained because it achieved the same measured retrieval performance with fewer chunks.

### Limitations

- The answerability threshold of 0.68 was empirically checked against the supplied 16-question evaluation set. It is an initial threshold, not a universally validated cutoff.
- Evaluation results apply to the supplied questions and policy documents; broader performance requires testing on additional questions and policy updates.
- The vector database is initialized in memory, so the policy knowledge base must be rebuilt when the assistant starts.
- ChromaDB and Sentence Transformers were executed in Google Colab because Windows Application Control blocked native DLL loading in the local environment. No security controls were bypassed.

### Output Files

- `policy_assistant.py` – policy loading, chunking, retrieval, answer generation, and fallback logic.
- `outputs/rag_eval.csv` – evaluation results for all 16 questions.
- `outputs/small_chunk_experiment.csv` – comparison of the two chunk-size configurations.

### Conclusion

The RAG policy assistant successfully retrieved relevant policy information, generated grounded answers, and handled unsupported questions with the required fallback response. Both chunk configurations achieved 12/12 retrieval accuracy on the answerable evaluation questions; the 400/60 configuration was selected for its smaller knowledge base.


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