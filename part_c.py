import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from pathlib import Path
import joblib

# ==========================================
# 1. LOAD DATA
# ==========================================

subscribers = pd.read_csv("data/clean/subscribers.csv")

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

print("Subscribers loaded:", subscribers.shape)

# ==========================================
# 2. K-MEANS CLUSTERING
# ==========================================

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

print("\nK-MEANS RESULTS")

kmeans_results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    kmeans_results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette": silhouette
    })

    print(
        f"K={k} | Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )

kmeans_results_df = pd.DataFrame(kmeans_results)

print("\nK-MEANS COMPARISON")
print(kmeans_results_df.to_string(index=False))
# ==========================================
# 3. FINAL K-MEANS MODEL (K=4)
# ==========================================

final_kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = final_kmeans.fit_predict(X_scaled)

# ==========================================
# 4. SEGMENT PROFILING
# ==========================================

profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

# Assign business names
risk_id = profile.loc[profile["churn_rate"].idxmax(), "segment_id"]
premium_id = profile.loc[profile["mean_recharge"].idxmax(), "segment_id"]

remaining_ids = [
    sid for sid in profile["segment_id"]
    if sid not in [risk_id, premium_id]
]

remaining_ids = sorted(
    remaining_ids,
    key=lambda sid: profile.loc[
        profile["segment_id"] == sid, "mean_hours"
    ].iloc[0],
    reverse=True
)

segment_names = {
    risk_id: "At-Risk",
    premium_id: "Premium",
    remaining_ids[0]: "Engaged",
    remaining_ids[1]: "Developing"
}

actions = {
    "At-Risk": "Prioritise retention calls and suitable recharge offers.",
    "Premium": "Provide loyalty benefits and premium plan recommendations.",
    "Engaged": "Encourage continued usage with relevant add-on offers.",
    "Developing": "Promote suitable plans and improve engagement."
}

profile["segment_name"] = profile["segment_id"].map(segment_names)
profile["recommended_action"] = profile["segment_name"].map(actions)

print("\nSEGMENT PROFILE")
print(profile.round(3).to_string(index=False))

# ==========================================
# 5. SAVE SEGMENT FILE
# ==========================================

segments = subscribers[["subscriber_id", "segment_id"]].copy()

segments["segment_name"] = segments["segment_id"].map(segment_names)

segments.to_csv(
    output_folder / "segments.csv",
    index=False
)

print("\nSegments saved:", len(segments))
# 5. NEW SUBSCRIBER SEGMENT ASSIGNMENT

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[cluster_features])

distances = np.linalg.norm(
    final_kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_cluster = int(np.argmin(distances))
predicted_cluster = int(final_kmeans.predict(new_scaled)[0])

cluster_name = profile.loc[
    profile["segment_id"] == nearest_cluster,
    "segment_name"
].iloc[0]

print("\nNEW SUBSCRIBER DISTANCES")
for cluster_id, distance in enumerate(distances):
    print(f"Cluster {cluster_id}: {distance:.4f}")

print("Nearest cluster:", nearest_cluster)
print("Segment name:", cluster_name)
print("KMeans prediction:", predicted_cluster)
print("Manual and KMeans match:", nearest_cluster == predicted_cluster)
# 6. CORRELATION ANALYSIS

corr_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = subscribers[corr_features].corr()
print("\nCORRELATION MATRIX")
print(corr_matrix.round(3))

print("\nCORRELATIONS ABOVE 0.90")
for i in range(len(corr_features)):
    for j in range(i + 1, len(corr_features)):
        value = corr_matrix.iloc[i, j]
        if abs(value) > 0.90:
            print(corr_features[i], "<->", corr_features[j], ":", round(value, 3))


# 7. RECHARGE PREDICTION

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

active = subscribers[subscribers["churned"] == 0].copy()

X = active[regression_features]
y = active["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAIN AND TEST SHAPES:", X_train.shape, X_test.shape)

# Linear Regression
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])
lr_pipeline.fit(X_train, y_train)

# Ridge Grid Search
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)
ridge_search.fit(X_train, y_train)

# Lasso Grid Search
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)
lasso_search.fit(X_train, y_train)

models = {
    "Linear Regression": lr_pipeline,
    "Ridge": ridge_search.best_estimator_,
    "Lasso": lasso_search.best_estimator_
}

print("\nREGRESSION RESULTS")

for name, model in models.items():
    predictions = model.predict(X_test)
    print("\n", name)
    print("Test R2:", round(r2_score(y_test, predictions), 4))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))

print("\nBEST RIDGE ALPHA:", ridge_search.best_params_)
print("RIDGE CV R2:", round(ridge_search.best_score_, 4))

print("\nBEST LASSO ALPHA:", lasso_search.best_params_)
print("LASSO CV R2:", round(lasso_search.best_score_, 4))

# Lasso coefficients
lasso_model = lasso_search.best_estimator_.named_steps["model"]

lasso_coefficients = pd.DataFrame({
    "feature": regression_features,
    "coefficient": lasso_model.coef_
})

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients)

print("\nEXACT ZERO COEFFICIENT FEATURES")
print(lasso_coefficients.loc[
    lasso_coefficients["coefficient"] == 0, "feature"
].tolist())

# Save best Ridge model for later use
joblib.dump(ridge_search.best_estimator_, output_folder / "best_ridge_model.joblib")
print("\nBEST RIDGE MODEL SAVED")
# 8. COEFFICIENT STABILITY EXPERIMENT

lr_coefficients = []
ridge_coefficients = []

for k in range(5):
    sample_X = X_train.sample(frac=0.8, random_state=k)
    sample_y = y_train.loc[sample_X.index]

    # Linear Regression
    lr_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])
    lr_stability.fit(sample_X, sample_y)

    lr_coefficients.append(
        lr_stability.named_steps["model"].coef_[
            regression_features.index("hours_watched_per_week")
        ]
    )

    # Ridge Regression
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])
    ridge_stability.fit(sample_X, sample_y)

    ridge_coefficients.append(
        ridge_stability.named_steps["model"].coef_[
            regression_features.index("hours_watched_per_week")
        ]
    )

print("\nCOEFFICIENT STABILITY")
print("Linear Regression std:", np.std(lr_coefficients))
print("Ridge Regression std:", np.std(ridge_coefficients))
# 9. REVENUE AT RISK

# Load Part B test scores
test_scores = pd.read_csv("outputs/test_scores.csv")

# Match test subscribers with their original subscriber data
priority_data = test_scores.drop(
    columns=["churned"],
    errors="ignore"
).merge(
    subscribers,
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge for all test subscribers
priority_data["predicted_next_recharge_inr"] = (
    ridge_search.best_estimator_.predict(
        priority_data[regression_features]
    )
)

# Calculate revenue at risk
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Add segment names
priority_data["segment_name"] = priority_data["segment_id"].map(
    dict(zip(profile["segment_id"], profile["segment_name"]))
)

# Select top 15 subscribers
retention_priority = priority_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Required output columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save output
retention_priority.to_csv(
    output_folder / "retention_priority.csv",
    index=False
)

print("\nREVENUE AT RISK")
print("Total revenue at risk: INR",
      round(retention_priority["revenue_at_risk_inr"].sum(), 2))

print("Actually churned in top 15:",
      int(retention_priority["churned"].sum()))

print("Rows saved:", len(retention_priority))
print("\nTOP 15 RETENTION PRIORITY")
print(retention_priority.to_string(index=False))

print("\nRETENTION PRIORITY FILE SAVED SUCCESSFULLY")