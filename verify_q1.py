import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT
    p.plan_name,
    ROUND(SUM(r.amount_inr), 2) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM subscribers s
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
"""

result = pd.read_sql_query(query, conn)
print(result.to_string(index=False))

conn.close()