
import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import mock_llm

from pydantic import BaseModel, ValidationError

from features import build_features
from llm_client import call_llm
from d4_rag import (
    POLICY_DIR,
    get_embedding_function,
    build_collection,
    retrieve,
)


# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

DB_PATH = Path("data/tataplay.db")
OUTPUT_DIR = Path("outputs")

MODEL_PATH = OUTPUT_DIR / "churn_model.joblib"
PRIORITY_PATH = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_PATH = OUTPUT_DIR / "segments.csv"
OUTPUT_PATH = OUTPUT_DIR / "retention_briefs.jsonl"

CUTOFF_DATE = "2026-03-31"
MODEL = joblib.load(MODEL_PATH)
PRIORITY_DATA = pd.read_csv(PRIORITY_PATH)
SEGMENTS = pd.read_csv(SEGMENTS_PATH)

EMBEDDING_FUNCTION, EMBEDDING_NAME = get_embedding_function()
CLIENT, COLLECTION, CHUNK_COUNTS = build_collection(
    size=400,
    overlap=60,
    embedding_function=EMBEDDING_FUNCTION
)

# --------------------------------------------------
# 2. PYDANTIC OUTPUT SCHEMA
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. READ SUBSCRIBER FACTS USING SQL
# --------------------------------------------------

def read_subscriber_facts(subscriber_id):
    """Read tenure and six-month failed recharge count from SQLite."""

    with sqlite3.connect(DB_PATH) as connection:
        result = pd.read_sql_query(
            """
            SELECT
                s.subscriber_id,
                s.tenure_months,
                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(TRIM(r.status)) = 'failed'
                            THEN 1
                            ELSE 0
                        END
                    ),
                    0
                ) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date >= '2025-10-01'
                AND r.recharge_date <= '2026-03-31'
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            connection,
            params=(subscriber_id,)
        )

    if result.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return result.iloc[0]


# --------------------------------------------------
# 4. BUILD THE SAME FEATURES USED IN PART B
# --------------------------------------------------

def build_subscriber_feature_row(subscriber_id, model):
    """Build one subscriber's feature row using the shared Part B function."""

    with sqlite3.connect(DB_PATH) as connection:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges",
            connection
        )

    features = build_features(
        subscribers,
        recharges,
        cutoff_date=CUTOFF_DATE
    )

    # Convert Python None values to NumPy NaN before prediction.
    features = features.replace({None: np.nan})

    feature_columns = list(model.feature_names_in_)

    subscriber_row = features[
        features["subscriber_id"] == subscriber_id
    ]

    if subscriber_row.empty:
        raise ValueError(f"No feature row found for {subscriber_id}")

    return subscriber_row[feature_columns]


# --------------------------------------------------
# 5. DETERMINE RISK BAND
# --------------------------------------------------

def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


# --------------------------------------------------
# 6. BUILD THE RETENTION BRIEF
# --------------------------------------------------


def build_brief(subscriber_id):
    """Build and validate one subscriber's retention brief."""

    sql_facts = read_subscriber_facts(subscriber_id)

    tenure_months = int(sql_facts["tenure_months"])
    n_failed = int(sql_facts["n_failed_6m"])

    # Re-score using the shared Part B feature function.
    feature_row = build_subscriber_feature_row(subscriber_id, MODEL)
    probability = float(MODEL.predict_proba(feature_row)[0, 1])

    # Compare against the Part C priority CSV.
    priority_row = PRIORITY_DATA[
        PRIORITY_DATA["subscriber_id"] == subscriber_id
    ]

    if priority_row.empty:
        raise ValueError(f"{subscriber_id} missing from priority CSV")

    priority_probability = float(
        priority_row.iloc[0]["churn_probability"]
    )

    assert round(probability, 4) == round(priority_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"model={probability:.4f}, "
        f"priority CSV={priority_probability:.4f}"
    )

    risk_band = get_risk_band(probability)

    # Retrieve the subscriber's segment.
    segment_row = SEGMENTS[
        SEGMENTS["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError(f"{subscriber_id} missing from segments.csv")

    segment = str(segment_row.iloc[0]["segment_name"])

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve(
        query,
        k=3,
        collection=COLLECTION
    )

    if not retrieved:
        raise ValueError(f"No policy chunks retrieved for {subscriber_id}")

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    allowed_policy_files = {
        path.name for path in POLICY_DIR.glob("*.txt")
    }

    system_message = (
        "RETENTION BRIEF\n"
        "Return JSON only, matching this schema:\n"
        '{"subscriber_id":"...",'
        '"risk_band":"High|Medium|Low",'
        '"recommended_action":"...",'
        '"policy_source":"..."}\n'
        "Use only the supplied policy context to choose the action. "
        "Do not invent offers or policy rules. "
        "The subscriber_id and risk_band must match the supplied facts. "
        "policy_source must be the filename of a supplied policy document."
    )

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]

    last_error = None

    for attempt in range(3):
        raw_response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            cleaned = raw_response.strip()

            cleaned = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                cleaned,
                flags=re.IGNORECASE
            ).strip()

            data = json.loads(cleaned)

            try:
                brief = RetentionBrief.model_validate(data)
            except AttributeError:
                brief = RetentionBrief.parse_obj(data)

            if brief.subscriber_id != str(subscriber_id):
                raise ValueError("Returned subscriber_id does not match facts.")

            if brief.risk_band != risk_band:
                raise ValueError("Returned risk_band does not match facts.")

            if brief.policy_source not in allowed_policy_files:
                raise ValueError("policy_source is not a valid policy filename.")

            return {
                "subscriber_id": str(subscriber_id),
                "churn_probability": round(probability, 6),
                "risk_band": risk_band,
                "tenure_months": tenure_months,
                "failed_recharges_6m": n_failed,
                "segment": segment,
                "brief": brief.model_dump()
                if hasattr(brief, "model_dump")
                else brief.dict()
            }

        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)

            if attempt == 2:
                break

            messages.append({
                "role": "assistant",
                "content": raw_response
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    f"{last_error}\n"
                    "Return corrected JSON only. Follow the original schema "
                    "and use the supplied facts and policy context."
                )
            })

    raise RuntimeError(
        f"Could not create a valid brief for {subscriber_id}: {last_error}"
    )


# --------------------------------------------------
# 7. RUN D5 FOR THE 15 PRIORITY SUBSCRIBERS
# --------------------------------------------------


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    if len(PRIORITY_DATA) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(PRIORITY_DATA)}"
        )

    print("\nD5 EMBEDDING MODEL:", EMBEDDING_NAME)
    print("D5 POLICY CHUNKS:", COLLECTION.count())

    if hasattr(mock_llm, "reset"):
        mock_llm.reset()

    results = []

    for subscriber_id in PRIORITY_DATA["subscriber_id"].astype(str):
        result = build_brief(subscriber_id)
        results.append(result)

        print(
            f"Completed {subscriber_id}: "
            f"{result['risk_band']} risk"
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    risk_counts = {}
    action_counts = {}

    for result in results:
        risk = result["risk_band"]
        action = result["brief"]["recommended_action"]

        risk_counts[risk] = risk_counts.get(risk, 0) + 1
        action_counts[action] = action_counts.get(action, 0) + 1

    print("\nD5 SUMMARY")
    print("Valid briefs:", len(results))
    print("Risk-band counts:", risk_counts)
    print("Recommended-action counts:", action_counts)
    print("OUTPUT:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
