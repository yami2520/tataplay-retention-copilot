
-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name,
    SUM(r.amount_INR) AS total_revenue_INR,
    ROUND(AVG(r.amount_INR), 2) AS average_recharge_INR,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM subscribers s
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_INR DESC;


-- Q2: Subscribers who never successfully recharged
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


-- Q3: Rank subscribers by successful recharge revenue within each city
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_INR), 0) AS total_revenue_INR
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),
ranked AS (
    SELECT
        subscriber_id,
        city,
        total_revenue_INR,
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


-- Q4: Running total for subscriber TP000010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_INR,
    SUM(amount_INR) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_INR
FROM recharges
WHERE subscriber_id = 'TP000010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
