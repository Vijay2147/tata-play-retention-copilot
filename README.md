# Tata Play Subscriber Retention & Support Copilot

An end-to-end data science and AI project designed to help Tata Play understand subscriber churn, identify revenue at risk, prioritize retention opportunities, and automate customer-support workflows using machine learning, large language models (LLMs), and retrieval-augmented generation (RAG).

---

## Overview

Customer retention is an important challenge for subscription-based businesses. Identifying subscribers who may discontinue their service, understanding their behavior, and providing timely retention offers can help reduce churn and protect recurring revenue.

This project develops a data-driven retention and support system using a simulated Tata Play subscriber dataset.

The project combines:

- Data cleaning and SQL analytics
- Machine learning-based churn prediction
- Customer segmentation using K-Means clustering
- Recharge spend prediction
- Revenue-at-risk analysis
- LLM-based ticket classification
- Structured information extraction using Pydantic
- Retrieval-Augmented Generation (RAG) for policy assistance
- A retention copilot that generates validated subscriber-level retention briefs

## Project Objectives

1. Build a clean and reliable subscriber and recharge database.
2. Analyze revenue, recharge activity, and subscriber behavior using SQL.
3. Predict subscriber churn using machine learning.
4. Identify meaningful subscriber segments.
5. Estimate future recharge spend and revenue at risk.
6. Classify customer-support tickets using an LLM.
7. Extract structured information from support tickets.
8. Build a policy assistant using RAG.
9. Generate personalized, policy-grounded retention recommendations.

---

# Technology Stack

| Area | Tools and Technologies |
|---|---|
| Programming | Python 3.11 |
| Data manipulation | Pandas, NumPy |
| Database | SQLite |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| LLM integration | OpenRouter, supplied mock LLM |
| Prompt engineering | LangChain Core |
| Structured output | Pydantic |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Development | VS Code, Jupyter Notebook |
| Execution environment | Windows 11, Google Colab |
| Version control | Git, GitHub |

---

# Project Structure

```text
tata-play-retention-copilot/
│
├── data/
│   ├── raw/
│   │   ├── subscribers.csv
│   │   ├── recharges.csv
│   │   └── tickets.csv
│   │
│   ├── clean/
│   │   ├── subscribers_clean.csv
│   │   ├── recharges_clean.csv
│   │   └── subscriber_churn_predictions.csv
│   │
│   ├── policies/
│   │   ├── cancellation_policy.txt
│   │   ├── plan_change_policy.txt
│   │   ├── recharge_and_refund_policy.txt
│   │   ├── retention_offers_policy.txt
│   │   └── technical_support_policy.txt
│   │
│   ├── tataplay.db
│   └── tata_play_churn_model.joblib
│
├── sql/
│   └── queries.sql
│
├── outputs/
│   ├── rag_eval.csv
│   ├── retention_priority.csv
│   ├── retention_briefs.jsonl
│   └── ticket_extractions.jsonl
│
├── models/
│   └── all-MiniLM-L6-v2/       # Local embedding model
│
├── audit_raw.py
├── build_database.py
├── build_model_table.py
├── check_leakage.py
├── clean_data.py
├── cluster_subscribers.py
├── correlation_analysis.py
├── copilot.py
├── evaluate_tuned_rf.py
├── features.py
├── feature_importance.py
├── final_test_evaluation.py
├── generate_data.py
├── inspect_features.py
├── llm_client.py
├── mock_llm.py
├── policy_assistant.py
├── prepare_features.py
├── preprocess_data.py
├── profile_segments.py
├── revenue_at_risk.py
├── run_sql.py
├── save_model.py
├── score_subscribers.py
├── spend_prediction.py
├── split_data.py
├── stability_experiment.py
├── threshold_analysis.py
├── ticket_classifier.py
├── ticket_extractor.py
├── train_baseline.py
├── train_logistic.py
├── train_random_forest.py
├── tune_random_forest.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The tree describes the local project layout. The `.gitignore` excludes certain generated files and local assets, including the virtual environment, database, saved model, prediction artifacts, and embedding-model cache. These must be generated or supplied as described in the reproduction instructions.

---

# Part A — Data Foundation and SQL Analytics

## Objective

Build a reliable data foundation for subscriber retention analysis and customer-support automation.

The work includes generating and auditing the data, cleaning inconsistent records, creating a SQLite database, and answering business questions using SQL.

## 1. Data Generation

The project uses generated subscriber, recharge, support-ticket, plan, and policy data.

Generated dataset sizes:

| Dataset | Records |
|---|---:|
| Subscribers | 2,415 |
| Recharges | 13,055 |
| Support tickets | 150 |
| Policy documents | 5 |

The generated data includes subscriber attributes, recharge transactions, support activity, subscription information, and churn-related fields.

## 2. Data Quality Audit

The raw datasets were examined for:

- Missing values
- Duplicate records
- Invalid numeric values
- Inconsistent category labels
- Incorrect city spellings
- Invalid age values
- Unknown subscriber references
- Inconsistent recharge statuses

### Subscriber audit

| Data quality issue | Result |
|---|---:|
| Raw subscriber records | 2,415 |
| Exact duplicate records | 15 |
| Distinct subscriber IDs | 2,400 |
| Missing age values | 99 |
| Missing payment-mode values | 116 |
| Missing next-cycle recharge values | 516 |
| City spelling variants | 22 |
| Auto-renew category variants | 6 |
| Age values outside the valid range | 6 |

### Recharge audit

| Data quality issue | Result |
|---|---:|
| Raw recharge records | 13,055 |
| Exact duplicate records | 60 |
| Distinct recharge IDs | 12,995 |
| Non-numeric recharge amounts | 366 |
| Recharge status variants | 6 |
| Unknown subscriber IDs | 10 |

## 3. Data Cleaning

Cleaning operations included:

- Removing exact duplicate subscriber records.
- Removing duplicate recharge transactions.
- Standardizing city names.
- Standardizing auto-renew categories.
- Standardizing recharge statuses.
- Converting recharge amounts into numeric values.
- Handling invalid and missing values.
- Preserving missing values where appropriate instead of inventing information.

### Cleaned dataset summary

| Metric | Result |
|---|---:|
| Clean subscribers | 2,400 |
| Clean recharge records | 12,985 |
| Rebuilt non-numeric recharge amounts | 364 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Successful recharge revenue | ₹6,457,573 |

### Subscriber distribution by city

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

Some missing subscriber attributes were retained after cleaning rather than filled with arbitrary values.

## 4. SQLite Database

The cleaned data was loaded into a SQLite database.

The database contains four primary tables:

- `subscribers`
- `recharges`
- `plans`
- `tickets`

The database provides a structured foundation for SQL analytics and later copilot workflows.

## 5. SQL Analysis

Four core SQL analyses were implemented.

### Query 1 — Revenue by Plan

Calculated successful recharge revenue grouped by subscription plan.

**Business purpose:** Understand which plans contribute most to recharge revenue.

### Query 2 — Subscribers Without Successful Recharges

Identified subscribers who did not have a successful recharge.

**Result:** 76 subscribers.

**Business purpose:** Identify subscribers who may need recharge assistance or retention intervention.

### Query 3 — Revenue Ranking Within Each City

Used SQL window functions, including ranking functions, to rank subscribers by revenue within each city.

**Business purpose:** Identify high-value subscribers across geographic markets.

**Validation note:** The generated database has two Kolkata subscribers tied at rank 1, while the project reference expects three. The SQL ranking logic and recharge records for the two top-ranked Kolkata subscribers were checked. The actual result was retained rather than modifying valid data to force the reference count.

### Query 4 — Running Recharge Revenue

Used a SQL window function to calculate cumulative recharge revenue for subscriber `TP00010`.

**Result:** Five successful recharge records were included, each contributing ₹498.

| Recharge count | Running revenue |
|---:|---:|
| 1 | ₹498 |
| 2 | ₹996 |
| 3 | ₹1,494 |
| 4 | ₹1,992 |
| 5 | ₹2,490 |

## Part A Deliverables

- Raw data generation
- Data quality audit
- Cleaned subscriber and recharge datasets
- SQLite database
- Four SQL business analyses
- SQL query documentation

---

# Part B — Churn Prediction

## Objective

Develop a machine learning model to predict which subscribers are likely to churn in April 2026 using information available through March 31, 2026.

The model is designed to support retention decisions by identifying subscribers who may need intervention.

## 1. Target Variable

The target variable is:

`churned`

The dataset contains:

| Churn status | Subscribers |
|---|---:|
| Churned | 514 |
| Not churned | 1,886 |
| **Total** | **2,400** |

**Overall churn rate: 21.42%**

## 2. Data Leakage Prevention

The following columns were excluded because they could reveal information about the target or would not be appropriate for prediction:

- `closure_request_logged`
- `next_cycle_recharge_inr`
- `subscriber_id`

The model uses information available within the defined observation window.

## 3. Feature Engineering

Recharge activity was aggregated over the six-month period from October 1, 2025, through March 31, 2026.

Three features were engineered:

| Feature | Description |
|---|---|
| `n_success_6m` | Number of successful recharges in six months |
| `n_failed_6m` | Number of failed recharges in six months |
| `recency_days` | Days since the most recent successful recharge |

The feature engineering logic was implemented in a shared function in `features.py`.

Missing recharge recency values were preserved where a subscriber had no successful recharge in the observation window.

## 4. Train, Validation, and Test Split

A stratified split was performed using `random_state=42`.

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |
| **Total** | **2,400** |

The split proportions were:

- Training: 60%
- Validation: 20%
- Test: 20%

The preprocessing pipeline used:

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.

The preprocessing transformations were fitted using training data only.

The final processed feature matrix contained 31 features.

## 5. Model Development

The following models were evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest

### Validation results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.7854 | — | 0.0000 | — | — |
| Logistic Regression | 0.7271 | 0.4255 | 0.7767 | 0.5498 | 0.8339 |
| Tuned Random Forest | — | — | 0.7476 | 0.6039 | 0.8447 |

The Dummy Classifier predicted no positive churn cases, demonstrating why accuracy alone is not sufficient for an imbalanced churn problem.

The initial Random Forest showed signs of overfitting. Hyperparameter tuning reduced the gap between training and validation performance.

## 6. Random Forest Hyperparameter Tuning

The selected configuration was:

```python
RandomForestClassifier(
    max_depth=10,
    min_samples_leaf=5,
    min_samples_split=5,
    n_estimators=300
)
```

Cross-validation F1-score: **0.6056**

Validation F1-score: **0.6039**

## 7. Business Cost-Based Threshold Selection

The model's probability threshold was evaluated using the business cost assumptions:

| Prediction error | Cost |
|---|---:|
| False Negative | ₹1,200 |
| False Positive | ₹300 |

A false negative represents a subscriber who churns but is not identified for retention intervention.

A false positive represents a subscriber who receives unnecessary retention attention.

The validation threshold grid tested values between 0.20 and 0.70.

The selected threshold was:

**0.50**

Validation confusion matrix:

| Metric | Count |
|---|---:|
| True Positive | 77 |
| False Positive | 75 |
| True Negative | 302 |
| False Negative | 26 |

Validation business cost: **₹53,700**

## 8. Final Test Evaluation

The selected model and threshold were evaluated on the held-out test set.

| Metric | Test result |
|---|---:|
| Accuracy | 0.7792 |
| Precision | 0.4906 |
| Recall | 0.7573 |
| F1-score | 0.5954 |
| ROC-AUC | 0.8599 |
| True Negatives | 296 |
| False Positives | 81 |
| False Negatives | 25 |

Test business cost: **₹54,300**

The model identifies a substantial proportion of churn cases while balancing unnecessary retention interventions against missed churners.

## 9. Feature Importance

The most important Random Forest features included:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.241 |
| `tenure_months` | 0.089 |
| `n_success_6m` | 0.084 |
| `recency_days` | 0.075 |

These values represent model feature importance, not causal effects.

Support-call activity was the strongest feature in the fitted model.

## 10. Churn Predictions

The trained model was saved using Joblib:

`data/tata_play_churn_model.joblib`

Subscriber-level predictions were saved to:

`data/clean/subscriber_churn_predictions.csv`

The prediction file contains:

- Subscriber ID
- Churn probability
- Predicted churn class
- Risk category

Risk categories:

| Risk category | Rule |
|---|---|
| High Risk | Probability ≥ 0.40 |
| Low Risk | Probability < 0.40 |

Prediction distribution:

| Risk category | Subscribers |
|---|---:|
| High Risk | 753 |
| Low Risk | 1,647 |
| **Total** | **2,400** |

These are retrospective model scores generated from the available dataset. They should not be interpreted as verified future churn outcomes.

## Part B Deliverables

- Shared recharge feature engineering
- Model-ready dataset
- Stratified train/validation/test split
- Preprocessing pipeline
- Model comparison
- Random Forest tuning
- Business cost-based threshold selection
- Final test evaluation
- Feature importance analysis
- Saved model
- Subscriber-level churn predictions

---

# Part C — Segments, Spend Model and Revenue at Risk

## Objective

Go beyond churn prediction by understanding different subscriber groups, estimating recharge spend, and identifying subscribers who represent the greatest potential revenue risk.

## 1. Subscriber Segmentation

K-Means clustering was used to identify subscriber segments.

The clustering features were:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardized before clustering.

Candidate cluster counts from K=2 through K=8 were evaluated using silhouette scores.

K=2 produced the highest silhouette score of approximately 0.420. However, K=4 was selected to provide more useful business interpretation and actionable subscriber profiles.

## 2. Four Subscriber Segments

The four resulting segments were:

| Segment | Subscriber profile | Count | Avg. tenure | Avg. weekly hours | Avg. monthly recharge | Churn rate |
|---|---|---:|---:|---:|---:|---:|
| 0 | Low-Spend Established | 593 | 23.58 | 7.08 | ₹301.33 | 22.43% |
| 1 | Mid-Spend Loyal | 543 | 34.16 | 22.24 | ₹559.73 | 13.44% |
| 2 | Premium | 480 | 34.20 | 33.64 | ₹942.32 | 10.62% |
| 3 | At-Risk | 784 | 6.32 | 14.85 | ₹513.51 | 32.78% |

### Segment interpretation

**Low-Spend Established**

Subscribers with longer tenure but relatively low viewing activity and recharge value.

**Mid-Spend Loyal**

Subscribers with established tenure, moderate viewing activity, and a comparatively low churn rate.

**Premium**

High-value subscribers with strong viewing activity, higher monthly recharge, and the lowest churn rate among the four segments.

**At-Risk**

Subscribers with shorter tenure and the highest observed churn rate.

The At-Risk segment is a useful candidate for early engagement and retention initiatives.

## 3. New Subscriber Segment Assignment

A new subscriber profile was evaluated:

| Feature | Value |
|---|---:|
| Tenure | 4 months |
| Weekly viewing hours | 15 |
| Monthly recharge | ₹520 |

The nearest cluster was:

**At-Risk**

Distance to the selected cluster center: approximately 0.15.

This illustrates how a new subscriber can be assigned to an existing behavioral segment.

## 4. Correlation Analysis

Correlation analysis showed strong relationships among viewing-related variables.

Examples:

| Feature relationship | Correlation |
|---|---:|
| Weekly hours and HD hours | 0.979 |
| Weekly hours and sports hours | 0.947 |
| Weekly hours and channels watched | 0.938 |
| Weekly hours and monthly recharge | 0.726 |

These high correlations indicate potential multicollinearity.

Consequently, individual regression coefficients should be interpreted carefully.

Correlation does not establish causation.

## 5. Recharge Spend Prediction

A regression model was developed to estimate monthly recharge spend for non-churned subscribers.

The modeling dataset contained **1,886 non-churned subscribers**.

The following models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression

The workflow included:

- 80/20 train/test split
- `random_state=42`
- Feature preprocessing
- Five-fold GridSearchCV
- Model comparison using R², MAE, and RMSE

### Model performance

| Model | Test R² | Approx. MAE | Approx. RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.1 | 24.7 |
| Ridge Regression | 0.993 | 20.1 | 24.7 |
| Lasso Regression | 0.993 | 20.1 | 24.7 |

Selected regularization parameters:

- Ridge alpha: 0.01
- Lasso alpha: 0.1

The models achieved very similar predictive performance on the test set.

Lasso reduced some coefficients to zero, including tenure, weekly viewing hours, and channels watched.

## 6. Coefficient Stability Analysis

Coefficient stability was evaluated using five different 80% subsamples.

The weekly viewing-hours coefficient was compared between Linear Regression and Ridge Regression with alpha 30.

### Linear Regression coefficients

```text
-5.7315
-1.7122
-4.8386
-7.7364
-4.7335
```

Standard deviation: **1.9451**

### Ridge Regression coefficients

```text
13.2598
15.5537
13.5812
13.0237
13.7861
```

Standard deviation: **0.8955**

Ridge Regression showed lower coefficient variability in this experiment.

This suggests greater coefficient stability under the tested sampling variations.

## 7. Revenue at Risk

The churn probability from the churn model was combined with predicted next recharge value.

The calculation was:

```python
revenue_at_risk = (
    churn_probability * predicted_next_recharge
)
```

The analysis was performed for 480 test subscribers.

The 15 highest-priority subscribers were saved to:

`outputs/retention_priority.csv`

### Top 15 priority subscribers

The total estimated revenue at risk across the top 15 was:

**₹11,536.66**

Of these 15 subscribers, 12 were observed to have churned in the retrospective dataset.

This represents an observed churn proportion of 80% within the selected group.

This retrospective result is not a guarantee of future retention performance.

## Part C Deliverables

- K-Means clustering
- Cluster evaluation
- Four subscriber segment profiles
- New subscriber segment assignment
- Correlation analysis
- Linear Regression model
- Ridge Regression model
- Lasso Regression model
- Coefficient stability comparison
- Revenue-at-risk calculation
- Top 15 retention priority list

---

# Part D — Support Copilot

## Objective

Build an AI-powered support and retention workflow that can classify customer tickets, extract structured information, retrieve relevant policy documents, and generate validated retention recommendations.

Part D contains five tasks.

## Task 1 — LLM Client

A reusable LLM client was implemented in `llm_client.py`.

The client supports:

- Supplied mock LLM mode
- Optional live LLM mode through OpenRouter
- Environment-variable-based API configuration
- Retry handling for HTTP 429 rate-limit responses
- Exponential backoff
- Runtime error handling
- Truncated-output warnings

The supplied `mock_llm.py` was used without modification.

### Validation

A 30-call test was performed.

| Metric | Result |
|---|---:|
| Successful calls | 30 |
| Total mock calls | 33 |
| Recovered rate-limit errors | 3 |

The test confirmed that retry handling worked as expected.

## Task 2 — Few-Shot Ticket Classification

Implemented in:

`ticket_classifier.py`

The ticket classification workflow uses LangChain Core components:

- `ChatPromptTemplate`
- Runnable pipeline
- `StrOutputParser`

Three prompt approaches were evaluated:

1. Weak prompt
2. Zero-shot prompt
3. Few-shot prompt

Four unreadable ticket records containing `...` were excluded from classification evaluation.

### Classification results

| Prompt approach | Classification accuracy |
|---|---:|
| Weak prompt | 0% valid classifications |
| Zero-shot | 84.25% |
| Few-shot | 97.26% |

Four misclassified tickets remained:

- T0041
- T0094
- T0110
- T0136

Few-shot prompting substantially improved classification performance.

## Task 3 — Structured Ticket Extraction with Pydantic

Implemented in:

`ticket_extractor.py`

The extraction workflow converts unstructured customer-support tickets into structured records.

A Pydantic model validates the extracted fields.

### Extracted fields

| Field | Type / constraint |
|---|---|
| `subscriber_id` | Optional string |
| `category` | Literal category |
| `urgency` | Integer from 1 to 5 |
| `wants_refund` | Boolean |

The workflow includes:

- Structured output validation
- Retry handling for invalid model responses
- Manual-review handling when validation fails

### Extraction results

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid after first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Total valid extractions | 146 |
| Total LLM calls | 209 |

Output:

`outputs/ticket_extractions.jsonl`

The output contains structured JSON Lines records.

## Task 4 — RAG Policy Assistant

Implemented in:

`policy_assistant.py`

A Retrieval-Augmented Generation system was developed using the five policy documents.

### Policy documents

1. `cancellation_policy.txt`
2. `plan_change_policy.txt`
3. `recharge_and_refund_policy.txt`
4. `retention_offers_policy.txt`
5. `technical_support_policy.txt`

### RAG architecture

The workflow consists of:

1. Load policy documents.
2. Split documents into smaller text chunks.
3. Generate embeddings using Sentence Transformers.
4. Store embeddings and document metadata in ChromaDB.
5. Retrieve relevant chunks using similarity search.
6. Provide retrieved policy context to the LLM.
7. Generate grounded answers or a fallback response.

### Configuration

| Component | Configuration |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Distance metric | Cosine |
| Initial chunk size | 400 characters |
| Initial overlap | 60 characters |
| Retrieval count | Top 3 |
| Total policy chunks | 13 |

### Chunk distribution

| Policy document | Chunks |
|---|---:|
| Cancellation policy | 2 |
| Plan change policy | 3 |
| Recharge and refund policy | 3 |
| Retention offers policy | 3 |
| Technical support policy | 2 |
| **Total** | **13** |

A second experiment used smaller chunks of 200 characters with 30-character overlap, resulting in 25 chunks.

### RAG evaluation

Sixteen questions were evaluated.

| Evaluation metric | Result |
|---|---:|
| Top-1 retrieval | 12/12 |
| Top-3 retrieval | 12/12 |
| Grounded answers | 12/12 |
| Correct fallback responses | 4/4 |

The retrieval and grounding metrics were calculated over the 12 questions with expected policy evidence. The remaining four questions tested the fallback behavior.

Evaluation output:

`outputs/rag_eval.csv`

### Environment limitation

The local Windows environment blocked required PyTorch and ChromaDB native dependencies through Windows Application Control errors.

Rather than bypassing the operating-system security controls, the RAG and retention-copilot workflows were executed and validated in Google Colab.

The ChromaDB collection was initialized using `get_or_create_collection()` and populated using `upsert()` to support repeatable initialization within the notebook session.

The vector database is rebuilt in memory from the policy documents during initialization.

## Task 5 — Retention Copilot

Implemented in:

`copilot.py`

The retention copilot combines:

- SQLite subscriber and recharge data
- Shared recharge feature engineering
- Saved churn prediction model
- Saved subscriber prediction results
- RAG policy retrieval
- LLM-generated retention recommendations
- Pydantic validation
- Business consistency checks

### Retention brief workflow

The `build_brief(subscriber_id)` function performs the following steps:

1. Retrieve subscriber information from SQLite.
2. Retrieve recharge history.
3. Rebuild the six-month recharge features.
4. Preserve missing values appropriately.
5. Load the saved churn prediction model.
6. Re-score the subscriber.
7. Compare the newly calculated probability with the saved prediction CSV.
8. Assign a churn risk band.
9. Retrieve the top three relevant policy chunks.
10. Generate a retention brief using the LLM.
11. Validate the JSON response using Pydantic.
12. Check whether the recommendation is consistent with the subscriber's risk and policy context.
13. Retry invalid responses when necessary.
14. Save the final result or mark it for manual review.

### Risk bands

| Risk band | Churn probability |
|---|---|
| High | ≥ 0.40 |
| Medium | ≥ 0.20 and < 0.40 |
| Low | < 0.20 |

### Retention offer rules

The copilot uses policy context and subscriber information to determine the appropriate action.

| Condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges in six months | Offer an auto-renew setup call and a 7-day grace extension |
| High risk and tenure of at least 12 months, when the failed-recharge condition does not apply | Offer a 15% loyalty discount on the next three recharges |
| High risk and neither of the above conditions applies | Offer a free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

The generated action must be supported by the retrieved policy context.

### Validation of 15 priority subscribers

The copilot was executed against the 15 subscribers in:

`outputs/retention_priority.csv`

All 15 subscribers had churn probabilities in the High Risk category.

| Validation metric | Result |
|---|---:|
| Total subscriber briefs | 15 |
| Successful briefs | 15 |
| Manual-review cases | 0 |
| Unique subscriber IDs | 15 |
| Missing required brief fields | 0 |
| Policy source consistency | 15/15 |
| High-risk subscribers | 15 |

### Recommended action distribution

| Recommended action | Count |
|---|---:|
| Loyalty discount | 6 |
| Free add-on pack | 5 |
| Auto-renew setup call and grace extension | 4 |
| **Total** | **15** |

All 15 briefs referenced `retention_offers_policy.txt` as their policy source, and each cited source was present in the retrieved policy context.

### Output format

The retention briefs are saved in JSON Lines format:

`outputs/retention_briefs.jsonl`

Each line contains a JSON object with:

- Subscriber ID
- Processing status
- Subscriber facts
- Retrieved policy sources
- Validated retention brief
- Error information, when applicable
- Raw LLM response

### Final Task 5 validation

The generated JSONL file was audited after execution.

Results:

- 15 records found.
- 15 unique subscriber IDs.
- 15 successful records.
- 0 manual-review records.
- 0 missing required brief fields.
- All 15 risk bands were High.
- All 15 policy sources matched retrieved context.
- Recommended action counts matched the expected 6, 5, and 4 distribution.

## Part D Deliverables

- Reusable LLM client
- Few-shot ticket classifier
- Pydantic ticket extractor
- RAG policy assistant
- Retention copilot
- Ticket extraction JSONL
- RAG evaluation CSV
- Retention brief JSONL
- Validation results

---

# Reproduce

## Requirements

- Python 3.11
- Git
- VS Code or another Python IDE
- Internet access for dependency installation and optional live LLM usage

## 1. Clone the repository

```bash
git clone https://github.com/Vijay2147/tata-play-retention-copilot.git
```

Navigate into the project:

```bash
cd tata-play-retention-copilot
```

## 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the project is being run in Google Colab, install the required dependencies in a notebook cell according to the project's environment configuration.

## 4. Generate and prepare the data

Run the data preparation scripts in the following order:

```powershell
python generate_data.py
python audit_raw.py
python clean_data.py
python build_database.py
```

Run the SQL analysis:

```powershell
python run_sql.py
```

## 5. Build the churn model

Build the model-ready dataset and create the stratified training, validation, and test splits:

```powershell
python build_model_table.py
python split_data.py
```

Run the model comparison and tuning workflow:

```powershell
python train_baseline.py
python train_logistic.py
python train_random_forest.py
python tune_random_forest.py
python evaluate_tuned_rf.py
```

Evaluate the business-cost threshold and final test performance:

```powershell
python threshold_analysis.py
python final_test_evaluation.py
```

Run feature importance analysis and save the trained model:

```powershell
python feature_importance.py
python save_model.py
```

Generate subscriber-level churn probabilities and risk categories:

```powershell
python score_subscribers.py
```

The workflow produces the saved model:

`data/tata_play_churn_model.joblib`

and subscriber-level predictions:

`data/clean/subscriber_churn_predictions.csv`

These files are required by the Part D retention copilot.

---

## 6. Run the Support Copilot

The Part D workflow uses the SQLite database, saved churn model, subscriber prediction file, retention-priority list, and policy documents.

### Environment

The ticket classification and extraction workflows use the supplied mock LLM by default. Live LLM access through OpenRouter is optional.

The RAG policy assistant and retention copilot were validated in Google Colab because the local Windows environment blocked certain PyTorch and ChromaDB native dependencies.

### 1. Prepare the project files

Create a ZIP archive of the project and upload it to Google Colab.

Ensure that the archive includes the following required files and directories:

- `data/tataplay.db`
- `data/tata_play_churn_model.joblib`
- `data/clean/subscriber_churn_predictions.csv`
- `data/policies/`
- `outputs/retention_priority.csv`
- `features.py`
- `policy_assistant.py`
- `copilot.py`
- `mock_llm.py`
- `llm_client.py`

Do not include the local `.venv` directory.

### 2. Install dependencies

Run the following in a Google Colab notebook cell:

```python
%pip install -q pandas numpy scikit-learn==1.9.1 joblib==1.6.0 pydantic==2.14.4 chromadb==1.5.9 sentence-transformers==6.3.0 langchain-core==1.8.4
```

### 3. Extract the project archive

Upload `tata_play_copilot.zip` using the Google Colab file upload interface, then extract it:

```python
import zipfile
from pathlib import Path

zip_path = "/content/tata_play_copilot.zip"
extract_dir = Path("/content/tata_play_copilot_fixed")

extract_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path, "r") as archive:
    archive.extractall(extract_dir)

print("Project extracted:", extract_dir.exists())
print("Project folder:", extract_dir)
```

Set the working directory to the extracted project folder:

```python
import os

os.chdir("/content/tata_play_copilot_fixed")
print("Current directory:", os.getcwd())
```

### 4. Initialize and validate the policy assistant

Change to the project root and initialize the RAG policy assistant:

```python
import os
os.chdir("/content/tata_play_copilot_fixed")

import policy_assistant

policy_assistant.initialize_policy_assistant()
```

The policy assistant loads the five policy documents, creates text chunks, generates embeddings, and initializes the ChromaDB collection.

Expected initialization:

- Policy documents loaded: 5
- Text chunks created: 13
- Vector collection initialized successfully

### 5. Run the retention copilot

Compile the copilot module:

```python
!python -m py_compile copilot.py
```

Run the retention workflow:

```python
import copilot

copilot.main()
```

The workflow processes the 15 subscribers in `outputs/retention_priority.csv`, retrieves relevant policy context, generates retention briefs, validates the structured responses, and saves the results.

### 6. Verify the output

The final output is:

`outputs/retention_briefs.jsonl`

The validated run produced:

| Validation metric | Result |
|---|---:|
| Total subscriber briefs | 15 |
| Successful briefs | 15 |
| Manual-review cases | 0 |
| Unique subscriber IDs | 15 |
| Missing required fields | 0 |
| Policy source consistency | 15/15 |

The vector database is initialized in memory from the policy documents during execution. It is not a persistent production database.

---
# Limitations and Next Steps

## Limitations

- The project uses simulated Tata Play subscriber, recharge, and support-ticket data rather than real production data.
- Churn predictions are based on the available historical dataset and should not be treated as guaranteed future outcomes.
- The churn model's performance may change when applied to real-world subscriber data.
- Subscriber segmentation and revenue-at-risk estimates depend on the selected features and modeling assumptions.
- The RAG policy assistant uses a small set of five policy documents and retrieves the top three relevant chunks.
- The ChromaDB vector collection is initialized in memory and is not a persistent production database.
- The retention copilot was validated in Google Colab because of local Windows dependency restrictions.

## Next Steps

- Validate the churn model using real subscriber and recharge data.
- Monitor model performance and recalibrate the churn probability threshold as new data becomes available.
- Expand the policy knowledge base and evaluate retrieval quality with a larger question set.
- Integrate the copilot with a customer-support platform for agent-assisted workflows.
- Add monitoring, logging, and human approval before applying retention offers to real subscribers.

---
# Conclusion

The Tata Play Subscriber Retention & Support Copilot demonstrates an end-to-end approach to combining data analytics, machine learning, and generative AI for subscription-business retention.

The project progresses from raw data generation and SQL analysis to churn prediction, customer segmentation, spend estimation, revenue-at-risk prioritization, support-ticket automation, policy retrieval, and personalized retention recommendations.

The final copilot brings these components together to generate structured, policy-grounded retention briefs for high-priority subscribers.

The project demonstrates how machine learning and LLM-based workflows can support customer retention decisions while maintaining validation, traceability, and business-rule consistency.

---

## Project Completion Checklist

- [x] Data generation
- [x] Data quality audit
- [x] Data cleaning
- [x] SQLite database creation
- [x] Four core SQL analyses
- [x] Churn feature engineering
- [x] Train/validation/test split
- [x] Churn model development and evaluation
- [x] Business cost-based threshold selection
- [x] Subscriber-level churn predictions
- [x] K-Means subscriber segmentation
- [x] Recharge spend prediction
- [x] Coefficient stability analysis
- [x] Revenue-at-risk calculation
- [x] Retention priority list
- [x] Reusable LLM client
- [x] Few-shot ticket classification
- [x] Pydantic structured extraction
- [x] RAG policy assistant
- [x] Retention copilot
- [x] Retention brief validation
- [x] Final JSONL output audit
- [x] GitHub repository documentation

**Project status: All four project parts completed and validated.**


## Author

**Vijay Pothala**

- **GitHub:** [@Vijay2147](https://github.com/Vijay2147)
- **Project:** Tata Play Subscriber Retention & Support Copilot

This project was developed as an end-to-end data science and AI capstone project, combining SQL, machine learning, LLMs, and RAG to solve subscriber retention and customer-support challenges.

If you find this project useful, feel free to explore the repository and connect through GitHub.
