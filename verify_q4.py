import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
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

result = pd.read_sql_query(query, conn)
print(result.to_string(index=False))

conn.close()