
import sqlite3
import joblib

conn = sqlite3.connect("data/tataplay.db")

for table in ["subscribers", "recharges", "plans"]:
    print("\nTABLE:", table)
    cursor = conn.execute(f"PRAGMA table_info({table})")
    print([row[1] for row in cursor.fetchall()])

conn.close()

model = joblib.load("outputs/churn_model.joblib")

print("\nMODEL TYPE:", type(model).__name__)
print("MODEL FEATURES:", model.feature_names_in_.tolist())
print("MODEL THRESHOLD:", model.churn_threshold)
