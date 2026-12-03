import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# 1. Load cleaned datasets
from features import build_features
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# 2. Set the prediction cutoff date
cutoff_date = pd.Timestamp("2026-03-31")
# 3. Build features using the shared function
model_data = build_features(
    subscribers,
    recharges,
    cutoff_date="2026-03-31"
)

# 4. Save feature dataset
model_data.to_csv("data/clean/churn_features.csv", index=False)

print("FEATURE ENGINEERING COMPLETE")
print("Rows:", len(model_data))
print("Columns:", len(model_data.columns))
print("\nNew features:")
print(model_data[[
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]].head())

from sklearn.model_selection import train_test_split

# Separate features and target

# Select only approved prediction features
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

X = model_data[numeric_features + categorical_features]
y = model_data["churned"]

print("\nFEATURE SELECTION COMPLETE")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total features:", X.shape[1])



# FIRST: Hold out 20% test data
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# SECOND: Split remaining 80% into 75% train and 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval,
    y_trainval,
    test_size=0.25,
    random_state=42,
    stratify=y_trainval
)

print("\nDATA SPLIT COMPLETE")
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))
print("Training churners:", int(y_train.sum()))
print("Validation churners:", int(y_val.sum()))
print("Test churners:", int(y_test.sum()))
print("Training churn rate:", round(y_train.mean() * 100, 2), "%")
print("Validation churn rate:", round(y_val.mean() * 100, 2), "%")
print("Testing churn rate:", round(y_test.mean() * 100, 2), "%")

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numeric preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("\nPREPROCESSING COMPLETE")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)
# ==========================================
# GRID SEARCH — TRAINING DATA ONLY
# ==========================================

cv_strategy = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

lr_grid = GridSearchCV(
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    {"C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1
)

print("\nLOGISTIC REGRESSION GRID SEARCH")
lr_grid.fit(X_train_processed, y_train)
best_lr_model = lr_grid.best_estimator_

print("Best LR parameters:", lr_grid.best_params_)
print("Best LR CV F1:", round(lr_grid.best_score_, 4))


rf_grid = GridSearchCV(
    RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
    {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 4, 5, 6, 8],
        "max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv_strategy,
    n_jobs=-1
)

print("\nRANDOM FOREST GRID SEARCH")
rf_grid.fit(X_train_processed, y_train)
best_rf_model = rf_grid.best_estimator_

print("Best RF parameters:", rf_grid.best_params_)
print("Best RF CV F1:", round(rf_grid.best_score_, 4))
# ==========================================
# THRESHOLD OPTIMIZATION ON VALIDATION ONLY
# ==========================================

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

def find_best_threshold(model, X_validation, y_validation):
    probabilities = model.predict_proba(X_validation)[:, 1]
    best_threshold = 0.5
    minimum_cost = float("inf")

    for threshold in np.arange(0.10, 0.91, 0.05):
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation, predictions, labels=[0, 1]
        ).ravel()

        cost = (fn * 1200) + (fp * 300)

        if cost < minimum_cost:
            minimum_cost = cost
            best_threshold = float(threshold)

    return best_threshold, minimum_cost


lr_threshold, lr_val_cost = find_best_threshold(
    best_lr_model, X_val_processed, y_val
)

rf_threshold, rf_val_cost = find_best_threshold(
    best_rf_model, X_val_processed, y_val
)

print("\nVALIDATION THRESHOLD RESULTS")
print("Logistic Regression threshold:", lr_threshold)
print("Logistic Regression validation cost:", lr_val_cost)
print("Random Forest threshold:", rf_threshold)
print("Random Forest validation cost:", rf_val_cost)

# Select model using validation cost only
if lr_val_cost <= rf_val_cost:
    selected_model = best_lr_model
    best_threshold = lr_threshold
    selected_model_name = "Logistic Regression"
else:
    selected_model = best_rf_model
    best_threshold = rf_threshold
    selected_model_name = "Random Forest"

print("\nSELECTED MODEL:", selected_model_name)
print("Selected threshold:", best_threshold)
print("Selected validation cost: INR", min(lr_val_cost, rf_val_cost))


# ==========================================
# FINAL TEST EVALUATION — ONCE ONLY
# ==========================================

test_probabilities = selected_model.predict_proba(X_test_processed)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

test_cost = (fn * 1200) + (fp * 300)

print("\nFINAL TEST EVALUATION")
print("Selected model:", selected_model_name)
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
print("\nClassification Report:")
print(classification_report(y_test, test_predictions, zero_division=0))
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)
print("Test Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
print("Test Precision:", round(precision_score(y_test, test_predictions, zero_division=0), 4))
print("Test Recall:", round(recall_score(y_test, test_predictions, zero_division=0), 4))
print("Test F1:", round(f1_score(y_test, test_predictions, zero_division=0), 4))
print("Test Business Cost: INR", test_cost)

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": best_rf_model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTOP 15 RANDOM FOREST FEATURES")
print(importance_df.head(15).to_string(index=False))

# Logistic Regression coefficients
coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": best_lr_model.coef_[0]
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    "absolute_coefficient", ascending=False
)

print("\nTOP 15 LOGISTIC REGRESSION COEFFICIENTS")
print(coefficient_df.head(15).to_string(index=False))
# SAVE PART B OUTPUTS

from pathlib import Path

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

# Save Random Forest feature importance
importance_df.to_csv(
    output_folder / "B1_random_forest_feature_importance.csv",
    index=False
)

# Save Logistic Regression coefficients
coefficient_df.to_csv(
    output_folder / "B2_logistic_regression_coefficients.csv",
    index=False
)

# Save test evaluation summary
evaluation_summary = pd.DataFrame({
    "metric": [
        "TN", "FP", "FN", "TP",
        "Accuracy", "Churn Recall", "Test Business Cost"
    ],
    "value": [
        tn, fp, fn, tp,
        accuracy_score(y_test, test_predictions),
recall_score(y_test, test_predictions),
test_cost
    ]
})

evaluation_summary.to_csv(
    output_folder / "B3_test_evaluation_summary.csv",
    index=False
)

print("\nPART B OUTPUT FILES SAVED SUCCESSFULLY")
print("Check the outputs folder.")# SAVE REQUIRED PART B SUBMISSION FILES

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

# Combine preprocessing and trained model
selected_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", selected_model)
])

# Preserve the selected threshold
selected_pipeline.churn_threshold = float(best_threshold)

# Save model
model_path = output_folder / "churn_model.joblib"
joblib.dump(selected_pipeline, model_path)

# Reload model
loaded_pipeline = joblib.load(model_path)

# Verify probabilities and predictions
loaded_probabilities = loaded_pipeline.predict_proba(X_test)[:, 1]

loaded_predictions = (
    loaded_probabilities >= loaded_pipeline.churn_threshold
).astype(int)

print(
    "\nMODEL SAVE/RELOAD CHECK:",
    np.array_equal(loaded_predictions, test_predictions)
)

# Create test scores with original subscriber IDs
test_scores = pd.DataFrame({
    "subscriber_id": model_data.loc[
        X_test.index, "subscriber_id"
    ].to_numpy(),
    "churn_probability": test_probabilities,
    "churned": y_test.to_numpy()
})

# Save test scores
test_scores.to_csv(
    output_folder / "test_scores.csv",
    index=False
)

print("TEST SCORES SAVED:", len(test_scores), "rows")
print("Columns:", ", ".join(test_scores.columns))
print("PART B REQUIRED FILES SAVED SUCCESSFULLY")
# ==========================================
# PART B: LEAKAGE CHECK
# ==========================================

from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Leakage columns must NOT be used in the final model
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

# Build training and validation datasets with leakage columns
X_train_leaky = model_data.loc[
    X_train.index,
    numeric_features + categorical_features
    + leakage_numeric + leakage_categorical
]

X_val_leaky = model_data.loc[
    X_val.index,
    numeric_features + categorical_features
    + leakage_numeric + leakage_categorical
]

# Separate preprocessing for leakage demonstration
leaky_preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features + leakage_numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features + leakage_categorical)
])

X_train_leaky_processed = leaky_preprocessor.fit_transform(X_train_leaky)
X_val_leaky_processed = leaky_preprocessor.transform(X_val_leaky)

# Same Random Forest settings for fair comparison
clean_rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

leaky_rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

clean_rf.fit(X_train_processed, y_train)
leaky_rf.fit(X_train_leaky_processed, y_train)

clean_predictions = clean_rf.predict(X_val_processed)
leaky_predictions = leaky_rf.predict(X_val_leaky_processed)

print("\nLEAKAGE COMPARISON")
print("Clean model accuracy:", round(
    accuracy_score(y_val, clean_predictions), 4
))
print("Clean model churn F1:", round(
    f1_score(y_val, clean_predictions, zero_division=0), 4
))
print("Leaky model accuracy:", round(
    accuracy_score(y_val, leaky_predictions), 4
))
print("Leaky model churn F1:", round(
    f1_score(y_val, leaky_predictions, zero_division=0), 4
))


# ==========================================
# PART B: DECISION TREE DEPTH COMPARISON
# ==========================================

print("\nDECISION TREE DEPTH COMPARISON")

for depth in range(1, 11):
    depth_model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    depth_model.fit(X_train_processed, y_train)
    depth_predictions = depth_model.predict(X_val_processed)

    print(
        "Depth:", depth,
        "| Accuracy:", round(
            accuracy_score(y_val, depth_predictions), 4
        ),
        "| Churn F1:", round(
            f1_score(y_val, depth_predictions, zero_division=0), 4
        )
    )