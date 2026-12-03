
from pathlib import Path
import sqlite3
import pandas as pd

# --------------------------------------------------
# PART A: DATA AUDIT, CLEANING AND SQLITE DATABASE
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUTPUTS = ROOT / "outputs"

CLEAN.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

# Load raw datasets
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")
plans = pd.read_csv(RAW / "plans.csv")

audit_records = []


def audit(name, df):
    print(f"\n{name}")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Exact duplicates:", df.duplicated().sum())
    print("Missing values:")
    print(df.isnull().sum().to_string())

    audit_records.append({
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "exact_duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum())
    })


print("\n========== PART A: DATA AUDIT ==========")

audit("SUBSCRIBERS RAW", subscribers)
audit("RECHARGES RAW", recharges)
audit("PLANS RAW", plans)


# --------------------------------------------------
# CLEAN SUBSCRIBERS
# --------------------------------------------------

print("\n========== CLEANING SUBSCRIBERS ==========")

subscribers = subscribers.drop_duplicates().copy()

if "subscriber_id" in subscribers.columns:
    subscribers = subscribers.drop_duplicates(
        subset=["subscriber_id"], keep="first"
    )

# Normalize city names
if "city" in subscribers.columns:
    city_map = {
        "natpegalu": "Bengaluru",
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune"
    }

    subscribers["city"] = subscribers["city"].apply(
        lambda x: city_map.get(str(x).strip().lower(), x)
        if pd.notna(x) else x
    )

# Normalize auto-renew values
if "auto_renew" in subscribers.columns:
    def clean_auto_renew(value):
        if pd.isna(value):
            return pd.NA

        value = str(value).strip().lower()

        if value in ["yes", "y", "true", "1"]:
            return "Yes"
        if value in ["no", "n", "false", "0"]:
            return "No"

        return pd.NA

    subscribers["auto_renew"] = subscribers["auto_renew"].apply(
        clean_auto_renew
    )

# Invalid ages become missing
if "age" in subscribers.columns:
    subscribers["age"] = pd.to_numeric(
        subscribers["age"], errors="coerce"
    )
    subscribers.loc[
        ~subscribers["age"].between(10, 100), "age"
    ] = pd.NA

subscribers.to_csv(CLEAN / "subscribers.csv", index=False)

print("Clean subscriber rows:", len(subscribers))
print("Subscriber cleaning saved.")


# --------------------------------------------------
# CLEAN RECHARGES
# --------------------------------------------------

print("\n========== CLEANING RECHARGES ==========")

recharges = recharges.drop_duplicates().copy()

if "recharge_id" in recharges.columns:
    recharges = recharges.drop_duplicates(
        subset=["recharge_id"], keep="first"
    )

# Remove unknown subscriber IDs
if "subscriber_id" in subscribers.columns:
    valid_ids = set(subscribers["subscriber_id"].dropna())
    recharges = recharges[
        recharges["subscriber_id"].isin(valid_ids)
    ].copy()

# Normalize status
if "status" in recharges.columns:
    recharges["status"] = (
        recharges["status"].astype("string").str.strip().str.lower()
    )

# Convert recharge amounts to numeric
if "amount_inr" in recharges.columns:
    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"].astype(str).str.replace(
            r"[^0-9.]", "", regex=True
        ),
        errors="coerce"
    ).astype("float64")

# Rebuild invalid amounts using subscriber monthly recharge
if (
    "amount_inr" in recharges.columns
    and "monthly_recharge_inr" in subscribers.columns
):
    monthly_amounts = pd.to_numeric(
        subscribers["monthly_recharge_inr"].astype(str).str.replace(
            r"[^0-9.]", "", regex=True
        ),
        errors="coerce"
    )

    monthly_amounts.index = subscribers["subscriber_id"]

    missing_amounts = recharges["amount_inr"].isna()

    if missing_amounts.any():
        recharges.loc[missing_amounts, "amount_inr"] = (
            recharges.loc[missing_amounts, "subscriber_id"]
            .map(monthly_amounts)
        )

# Parse dates
if "recharge_date" in recharges.columns:
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )

recharges.to_csv(CLEAN / "recharges.csv", index=False)
plans.to_csv(CLEAN / "plans.csv", index=False)

print("Clean recharge rows:", len(recharges))
print("Recharge cleaning saved.")
print("Plans copied to clean folder.")


# --------------------------------------------------
# FINAL CLEAN DATA AUDIT
# --------------------------------------------------

print("\n========== FINAL CLEAN DATA ==========")

audit("CLEAN SUBSCRIBERS", subscribers)
audit("CLEAN RECHARGES", recharges)
audit("CLEAN PLANS", plans)

# Save audit report
pd.DataFrame(audit_records).to_csv(
    OUTPUTS / "part_a_audit_summary.csv", index=False
)


# --------------------------------------------------
# CREATE SQLITE DATABASE
# --------------------------------------------------

print("\n========== SQLITE DATABASE ==========")

database_path = ROOT / "data" / "tataplay.db"

with sqlite3.connect(database_path) as connection:
    subscribers.to_sql(
        "subscribers", connection, if_exists="replace", index=False
    )

    recharges.to_sql(
        "recharges", connection, if_exists="replace", index=False
    )

    plans.to_sql(
        "plans", connection, if_exists="replace", index=False
    )

    print("SQLite tables created:")
    print(
        pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table'",
            connection
        ).to_string(index=False)
    )

print("\nPART A DATA CLEANING AND DATABASE COMPLETE!")
print("Database:", database_path)
print("Audit report:", OUTPUTS / "part_a_audit_summary.csv")
