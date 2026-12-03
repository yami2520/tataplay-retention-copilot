import sqlite3
import pandas as pd
from pathlib import Path

conn = sqlite3.connect("data/tataplay.db")
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

queries = {
    "Q1_revenue_by_plan": """
        SELECT p.plan_name,
               SUM(r.amount_inr) AS total_revenue_INR,
               ROUND(AVG(r.amount_inr), 2) AS average_recharge_INR,
               COUNT(DISTINCT s.subscriber_id) AS subscriber_count
        FROM subscribers s
        JOIN recharges r ON s.subscriber_id = r.subscriber_id
        JOIN plans p ON s.plan_id = p.plan_id
        WHERE LOWER(r.status) = 'success'
        GROUP BY p.plan_name
        ORDER BY total_revenue_INR DESC;
    """,

    "Q2_never_successfully_recharged": """
        SELECT s.subscriber_id, s.tenure_months, s.city
        FROM subscribers s
        LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND LOWER(r.status) = 'success'
        WHERE r.recharge_id IS NULL
        ORDER BY s.subscriber_id;
    """,

    "Q3_city_wise_rankings": """
        WITH subscriber_revenue AS (
            SELECT s.subscriber_id, s.city,
                   COALESCE(SUM(r.amount_inr), 0) AS total_revenue_INR
            FROM subscribers s
            LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
            AND LOWER(r.status) = 'success'
            GROUP BY s.subscriber_id, s.city
        ),
        ranked AS (
            SELECT *,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY total_revenue_INR DESC
                ) AS dense_rank_position,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY total_revenue_INR DESC, subscriber_id
                ) AS row_number_position
            FROM subscriber_revenue
        )
        SELECT *
        FROM ranked
        ORDER BY city, row_number_position;
    """,

    "Q4_running_total": """
        SELECT recharge_id, subscriber_id, recharge_date, amount_inr,
               SUM(amount_inr) OVER (
                   PARTITION BY subscriber_id
                   ORDER BY recharge_date, recharge_id
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
               ) AS running_total_INR
        FROM recharges
        WHERE subscriber_id = 'TP00010'
        AND LOWER(status) = 'success'
        ORDER BY recharge_date, recharge_id;
    """
}

for name, query in queries.items():
    result = pd.read_sql_query(query, conn)
    result.to_csv(output_dir / f"{name}.csv", index=False)
    print(f"{name}.csv saved | Rows: {len(result)}")

conn.close()
print("\nAll four SQL output files saved.")