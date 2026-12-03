# Tata Play Subscriber Retention & Support Co-Pilot

## 1. Overview

This project analyses Tata Play subscriber data to understand customer behaviour, predict subscription churn, identify customer segments, analyse revenue at risk, and build an AI-powered support and retention assistant.

### Project Objectives
- Clean and analyse subscriber and recharge data.
- Build a machine learning model to predict subscriber churn.
- Identify meaningful customer segments.
- Analyse customer spending and revenue at risk.
- Build an AI-powered support assistant using mock LLM responses and policy-based retrieval.

## 2. Reproduce

### Step 1: Create a virtual environment

```bash
python -m venv venv
```

### Step 2: Install dependencies

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 3: Generate project data

```powershell
.\venv\Scripts\python.exe generate_data.py
```

### Step 4: Run Part A

```powershell
.\venv\Scripts\python.exe part_a.py
```

### Step 5: Run Part B

```powershell
.\venv\Scripts\python.exe part_b.py
```

The project uses Python and a local virtual environment. No paid external services are required for the current data-generation and cleaning workflows.

## 3. Part A – Data Cleaning and SQL Analysis

### Data Cleaning
- Audited raw subscriber, recharge, and plan datasets.
- Removed duplicate records.
- Cleaned subscriber and recharge data.
- Handled missing and invalid values.
- Saved cleaned datasets in CSV format.
- Created a SQLite database containing cleaned tables.

### SQL Analysis
The following SQL analyses were performed:
- Revenue by subscription plan.
- Subscribers with no successful recharges.
- Subscriber rankings by city.
- Running recharge totals for an individual subscriber.

### Generated Outputs
- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/clean/plans.csv`
- `data/tataplay.db`
- `sql/queries.sql`

## 4. Part B – Churn Prediction

### Objective

Predict which Tata Play subscribers are likely to cancel their subscriptions in April 2026.

### Problem Framing

- **Decision:** Identify subscribers who are likely to churn.
- **Action:** Help the retention team prioritise subscribers for retention offers.
- **Target column:** Churn.
- **Target type:** Binary classification.
- **Cost of errors:** Missing a churner costs ₹1,200, while sending an unnecessary retention offer costs ₹300.

The dataset contains 2,400 subscribers, including 514 churners (21.42%).

### Feature Engineering

Created the following recharge-related features using data available up to 31 March 2026:

- `n_success_6m` – Number of successful recharges in the previous six months.
- `n_failed_6m` – Number of failed recharges in the previous six months.
- `recency_days` – Days since the most recent successful recharge.

### Selected Features

**Numerical features (12):**
- Tenure months
- Age
- Add-on count
- Monthly recharge amount
- Hours watched per week
- HD hours per week
- Sports hours per week
- Channels watched
- Support calls in the last 90 days
- Successful recharges in six months
- Failed recharges in six months
- Recharge recency

**Categorical features (4):**
- City
- Plan ID
- Payment mode
- Auto-renew status

The leakage columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the clean model.

### Data Splitting

Used stratified splitting with random state 42:

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Testing | 480 | 103 |

The test set was held out first. The remaining data was split into training and validation sets.

### Data Preprocessing

- Numerical features: Median imputation and StandardScaler.
- Categorical features: Most-frequent imputation and OneHotEncoder.
- One-hot encoding used `handle_unknown="ignore"`.
- The preprocessing transformations were fitted using training data only.
- The transformed dataset contained 31 features.
- Missing values were handled through the preprocessing pipeline.

### Model Development and Hyperparameter Tuning

Models evaluated:
- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest

Used GridSearchCV with StratifiedKFold (5 folds), random state 42, and F1 scoring.

**Best Logistic Regression:**
- Best C: 0.1
- Cross-validation F1: 0.6011

**Best Random Forest:**
- Number of estimators: 50
- Maximum depth: 6
- Maximum features: 5
- Cross-validation F1: 0.6034

### Threshold Optimisation

Business cost formula:

`Business Cost = (False Negatives × ₹1,200) + (False Positives × ₹300)`

Threshold selection was performed using validation data.

| Model | Selected threshold | Validation cost |
|---|---:|---:|
| Logistic Regression | 0.45 | ₹57,000 |
| Random Forest | 0.50 | ₹52,800 |

**Selected model:** Random Forest, based on its lower validation business cost.

### Leakage Comparison

| Model | Accuracy | Churn F1 |
|---|---:|---:|
| Clean model | 0.8229 | 0.5143 |
| Leaky model | 0.9833 | 0.9612 |

This comparison demonstrates how including leakage columns can produce misleadingly high performance.

### Final Test Evaluation

The selected Random Forest model was evaluated on the held-out test set using the selected threshold of 0.50.

**Confusion Matrix:**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 290 | 87 |
| Actual Churn | 26 | 77 |

| Metric | Result |
|---|---:|
| True Negatives | 290 |
| False Positives | 87 |
| False Negatives | 26 |
| True Positives | 77 |
| Accuracy | 0.7646 |
| Precision | 0.4695 |
| Churn Recall | 0.7476 |
| Churn F1 | 0.5768 |
| Test Business Cost | ₹57,300 |

The selected model passed all three final evaluation requirements:

- Test business cost ≤ ₹74,160.
- Churn recall ≥ 0.55.
- Churn F1 ≥ 0.50.

### Important Features

Top five Random Forest features:

1. Support calls in the last 90 days.
2. Successful recharges in six months.
3. Recharge recency.
4. Tenure in months.
5. Auto-renew status.

The Logistic Regression coefficients also showed that support calls and auto-renew status were important indicators in the model.

### Generated Output Files

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/B1_random_forest_feature_importance.csv`
- `outputs/B2_logistic_regression_coefficients.csv`
- `outputs/B3_test_evaluation_summary.csv`

The saved model was reloaded successfully and its predictions were verified. The test scores file contains 480 rows with the columns `subscriber_id`, `churn_probability`, and `churned`.

## 5. Part C – Customer Segmentation and Revenue Analysis

**Status:** Not started

Planned tasks:
- Perform customer segmentation using K-Means clustering.
- Analyse customer behaviour and spending patterns.
- Build models to estimate customer spending.
- Identify subscribers contributing to revenue at risk.
- Interpret results for business decision-making.

## 6. Part D – LLM-Powered Support and Retention Assistant
### D1 – LLM Client and API Reliability

**Objective**

Create a reusable LLM client to communicate with the mock or live LLM API and handle common API errors reliably.

**Implementation**

- Implemented `call_llm()` in `llm_client.py`.
- Supports configurable temperature and maximum token settings.
- Supports mock and live LLM modes through environment configuration.
- Handles HTTP 401 and 404 errors.
- Detects incomplete responses caused by token limits.
- Implements retry handling for HTTP 429 rate-limit errors.
- Verified stateless behaviour across independent requests.

**Testing Results**

- Authentication and endpoint error handling tested.
- Token-limit warning tested.
- Statelessness verified.
- 30 API calls tested.
- 3 rate-limit errors successfully recovered through retry handling.

**Output**

Reusable LLM client: `llm_client.py`.
**Status:** Not started

Planned tasks:
- Create an LLM client with mock responses.
- Classify customer support tickets.
- Extract structured information from support tickets.
- Build a policy-based retrieval assistant.
- Develop a retention support co-pilot.

## 7. Limitations and Next Steps

- Complete customer segmentation and revenue analysis.
- Complete the LLM-powered support assistant.
- Validate the results using appropriate evaluation metrics.
- Improve the system through further testing and evaluation.
## Part C — Customer Segmentation and Revenue at Risk

### 1. K-Means Clustering

K-Means clustering was performed on all 2,400 clean subscribers using:
- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

Features were standardized using `StandardScaler`. K-Means was evaluated for K values from 2 to 8 using `n_init=10` and `random_state=42`.

| K | Inertia | Silhouette |
|---|---:|---:|
| 2 | 3728.22 | 0.420 |
| 3 | 2812.96 | 0.346 |
| 4 | 2193.93 | 0.340 |
| 5 | 1781.09 | 0.343 |
| 6 | 1502.48 | 0.344 |
| 7 | 1292.83 | 0.364 |
| 8 | 1191.42 | 0.336 |

K=4 was selected considering the elbow trend and business interpretability. K=2 had the highest silhouette score, but a two-segment solution provided less detailed customer segmentation. Lower inertia at K=8 is expected because increasing the number of clusters generally reduces within-cluster distances; inertia alone does not determine the best K.

### 2. Segment Profiles and Business Actions

The four segments were named using their business characteristics:

| Segment | Subscribers | Mean Tenure | Mean Weekly Hours | Mean Recharge (₹) | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Developing | 593 | 23.583 | 7.077 | 301.325 | 22.4% |
| Engaged | 543 | 34.162 | 22.239 | 559.727 | 13.4% |
| Premium | 480 | 34.202 | 33.639 | 942.323 | 10.6% |
| At-Risk | 784 | 6.316 | 14.851 | 513.508 | 32.8% |

- **At-Risk:** Prioritise retention calls and suitable recharge offers.
- **Premium:** Provide loyalty benefits and premium plan recommendations.
- **Engaged:** Encourage continued usage with relevant add-on offers.
- **Developing:** Promote suitable plans and improve engagement.

Churn was used to describe the clusters, not to create them. Cluster IDs are arbitrary labels.

The new subscriber (4 months tenure, 15 weekly viewing hours and ₹520 monthly recharge) was assigned to the At-Risk segment. Manual Euclidean distance calculation and `KMeans.predict()` both returned cluster 3.

### 3. Correlation and Recharge Prediction

The following feature pairs had absolute correlation greater than 0.90:

| Feature Pair | Correlation |
|---|---:|
| Weekly hours and HD hours | 0.979 |
| Weekly hours and sports hours | 0.947 |
| Weekly hours and channels watched | 0.938 |
| HD hours and sports hours | 0.927 |
| HD hours and channels watched | 0.921 |

Only non-churned subscribers were used to predict `next_cycle_recharge_inr` from seven features. The data was split into 1,508 training rows and 378 test rows.

| Model | Test R² | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 0.993 | 20.16 | 24.70 |
| Ridge | 0.993 | 20.16 | 24.70 |
| Lasso | 0.993 | 20.11 | 24.65 |

- Best Ridge alpha: 0.01
- Best Ridge cross-validation R²: 0.9941
- Best Lasso alpha: 0.1
- Best Lasso cross-validation R²: 0.9941

Lasso produced exact zero coefficients for `tenure_months`, `hours_watched_per_week` and `channels_watched`, showing how regularization can remove redundant features when predictors are correlated.

### 4. Coefficient Stability

Five 80% subsamples of the training data were used to compare coefficient stability.

| Model | Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge had lower coefficient variation, demonstrating greater stability in the presence of correlated features.

### 5. Revenue at Risk

The best Ridge model predicted next-cycle recharge for the 480 Part B test subscribers. Revenue at risk was calculated using churn probability multiplied by predicted next-cycle recharge.

Top 15 retention-priority results:
- Total revenue at risk: **₹11,364.31**
- Subscribers who actually churned: **11 out of 15**
- Output rows: **15**

The priority list uses test-set subscribers whose outcomes are already known. It demonstrates the prioritisation method and is not a forward-looking evaluation.

### Part C Output Files

- `outputs/segments.csv` — 2,400 subscriber segment assignments.
- `outputs/retention_priority.csv` — Top 15 retention priorities.
- `outputs/best_ridge_model.joblib` — Saved best Ridge model.
### D2 — Prompt Design and Few-Shot Classification

**Dataset:** 150 tickets, of which 146 were readable. Four unreadable tickets containing `...` were excluded. Used all 13 examples from `few_shot_examples.csv`.

Three classification prompts were evaluated: weak prompt, strong zero-shot prompt, and few-shot prompt.

#### Classification Results

| Prompt | Valid Labels | Correct Predictions | Accuracy | Recovered 429 Responses |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0/146 | 0.00% | 18 |
| Strong Zero-Shot | 146/146 | 123/146 | 84.25% | 18 |
| Few-Shot | 146/146 | 142/146 | 97.26% | 18 |

The few-shot prompt achieved the highest accuracy of 97.26%.

**Output file:** `outputs/ticket_classification.csv`

#### Four Incorrect Few-Shot Predictions

| Ticket ID | Actual Category | Predicted Category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

**Common pattern:** All four tickets contain two intents or pieces of context. For example, a cancellation request may be combined with a signal or picture problem.

**Proposed improvement:** I would improve the prompt with examples of tickets containing multiple intents and instruct the classifier to prioritize the customer's main requested action while considering supporting context. I would also add a multi-intent detection step before assigning the final single category.

#### Chain-of-Thought Prompting

Chain-of-thought prompting may be useful for complex tickets that require several reasoning steps to identify the customer's primary issue. It is not necessary here because the task has only four fixed labels, and few-shot examples already achieve 97.26% accuracy with lower token usage.
### D3 — Structured Ticket Extraction with Pydantic

Implemented structured ticket extraction using a Pydantic model and LangChain's `PydanticOutputParser`.

**Validation fields:**
- `subscriber_id`: Optional string
- `category`: One of billing, signal, plan_change, cancellation, or other
- `urgency`: Integer between 1 and 5
- `wants_refund`: Boolean

**Validation demonstrations:**
- String urgency `"3"` was successfully converted to integer `3`.
- Invalid urgency values were rejected.
- Invalid category values were rejected.

**Extraction results:**

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after retry | 28 |
| Manual review | 4 |
| Invalid JSON failures | 16 |
| Schema errors | 16 |
| Recovered rate limits | 23 |
| Tickets requesting refunds | 31 |
| Null subscriber IDs | 75 |

The extraction process retries validation failures by appending the model's previous response and validation error to the conversation.

Four tickets remained in manual review after retries. In a production system, these tickets should be referred to a human support agent rather than treating uncertain extractions as valid.

**Output:** `outputs/ticket_extractions.jsonl`
### D4 – Policy-Based Retrieval-Augmented Generation (RAG)

**Objective**

Build a policy-based retrieval system to retrieve relevant information from Tata Play policy documents and evaluate retrieval quality.

**Implementation**

- Loaded five policy text files.
- Split documents into chunks of 400 characters with 60-character overlap.
- Stored policy chunks in an in-memory ChromaDB collection.
- Used cosine similarity for retrieval.
- Used ONNXMiniLM_L6_V2 as the embedding model because Sentence Transformers was unavailable.
- Retrieved the top 3 relevant policy chunks for each query.

**Evaluation Results**

- Total policy chunks: 13.
- Answerable queries evaluated: 12.
- Top-1 retrieval accuracy: 12/12.
- Top-3 retrieval accuracy: 12/12.
- Keyword baseline accuracy: 9/12.
- Grounded answers contained the expected facts: 12/12.
- Unanswerable queries correctly returned the required fallback: 4/4.

**Chunk Configuration Comparison**

A second configuration using 200-character chunks and 30-character overlap produced 25 chunks. Expected facts appeared in the top 3 results for 11/12 queries, and grounded answers were correct for 8/12.

**Output**

Evaluation results: `outputs/rag_eval.csv`.
## Part D5 — Retention Copilot

### Implementation
- Created `copilot.py` with `build_brief(subscriber_id)` functionality.
- Reused the shared `build_features()` function from `features.py`, imported by both `part_b.py` and `copilot.py`.
- Retrieved subscriber tenure and six-month failed recharge counts from the SQLite database using SQL.
- Re-scored subscribers using the saved churn model and checked probabilities against `retention_priority.csv` to four decimal places.
- Assigned risk bands using the required thresholds: High ≥ 0.40, Medium ≥ 0.20, Low < 0.20.
- Retrieved the top three policy chunks using ChromaDB and the D4 retrieval functions.
- Used Pydantic validation with retry handling for the generated JSON briefs.

### Results
- Priority subscribers processed: 15
- Valid retention briefs generated: 15
- High risk: 15
- Medium risk: 0
- Low risk: 0

### Recommended actions
- Auto-renew setup call and 7-day grace extension: 3
- 15% loyalty discount on the next three recharges: 7
- Free add-on pack for 2 months: 5
- No retention offer: 0

All 15 recommendations were checked against the retention policy rules. All briefs used `retention_offers_policy.txt` as their policy source.

### Retrieval configuration
- Embedding model: `ONNXMiniLM_L6_V2`
- Chunk size: 400
- Overlap: 60
- Total policy chunks: 13
- Retrieved context: top 3 chunks

### Output
Generated `outputs/retention_briefs.jsonl`, containing one validated retention brief per priority subscriber.
