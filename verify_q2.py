import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT
    s.subscriber_id,
    s.tenure_months,
    s.city
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;
"""

result = pd.read_sql_query(query, conn)

print("Q2 subscriber count:", len(result))
print(result.head(10).to_string(index=False))

conn.close()