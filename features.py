
import pandas as pd


def build_features(subscribers, recharges, cutoff_date="2026-03-31"):
    """
    Build the same six-month recharge features used in Part B.
    Accepts subscriber and recharge DataFrames.
    """

    cutoff_date = pd.Timestamp(cutoff_date)
    window_start = cutoff_date - pd.DateOffset(months=6) + pd.Timedelta(days=1)

    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recent = recharges[
        (recharges["recharge_date"] >= window_start)
        & (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    recent["status"] = recent["status"].str.lower().str.strip()

    success = (
        recent[recent["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    failed = (
        recent[recent["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    last_success = (
        recent[recent["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        cutoff_date - last_success
    ).dt.days.rename("recency_days")

    model_data = subscribers.copy()

    model_data = model_data.join(success, on="subscriber_id")
    model_data = model_data.join(failed, on="subscriber_id")
    model_data = model_data.join(recency, on="subscriber_id")

    model_data["n_success_6m"] = (
        model_data["n_success_6m"].fillna(0)
    )

    model_data["n_failed_6m"] = (
        model_data["n_failed_6m"].fillna(0)
    )

    return model_data
