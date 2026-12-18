
-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_monthly_charges_inr,
    ROUND(AVG(s.churned) * 100, 2) AS churn_percentage
FROM plans p
INNER JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscriber_count
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION ALL
        SELECT subscriber_id FROM router
    )) AS n_union_all,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        UNION
        SELECT subscriber_id FROM router
    )) AS n_union,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        INTERSECT
        SELECT subscriber_id FROM router
    )) AS n_intersect,

    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing
        EXCEPT
        SELECT subscriber_id FROM router
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_avg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_avg AS (
    SELECT AVG(resolution_hours) AS overall_avg_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
)
SELECT
    b.subscriber_id,
    b.n_tickets,
    ROUND(b.avg_hours, 1) AS avg_hours
FROM billing_avg b
WHERE b.avg_hours > (
    SELECT overall_avg_hours
    FROM overall_avg
)
ORDER BY b.avg_hours DESC, b.subscriber_id
LIMIT 5;

-- name: q07_top_per_city
-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr

    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_calculations AS (
    SELECT
        subscriber_id,
        month,
        usage_gb,

        LAG(usage_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_usage,

        AVG(usage_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_average

    FROM monthly_usage
),
october_data AS (
    SELECT *
    FROM usage_calculations
    WHERE month = '2026-10'
)
SELECT
    subscriber_id,
    ROUND(usage_gb, 2) AS usage_oct_gb,
    ROUND(previous_month_usage, 2) AS usage_sep_gb,
    ROUND(
        (usage_gb - previous_month_usage)
        * 100.0 / NULLIF(previous_month_usage, 0),
        2
    ) AS usage_change_pct,
    ROUND(moving_average, 2) AS usage_3m_avg_gb
FROM october_data
ORDER BY subscriber_id;


-- name: q09_features
WITH ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_summary AS (
    SELECT
        subscriber_id,
        COUNT(ticket_id) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_window AS (
    SELECT
        subscriber_id,
        month,
        usage_gb,
        LAG(usage_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_usage,
        AVG(usage_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg
    FROM monthly_usage
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ts.tickets_90d,
    ts.avg_resolution_hours,
    hp.high_priority_tickets,
    ROUND(
        (uw.usage_gb - uw.previous_usage)
        * 100.0 / NULLIF(uw.previous_usage, 0),
        2
    ) AS usage_change_pct,
    ROUND(uw.usage_3m_avg, 2) AS usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_summary ts
    ON s.subscriber_id = ts.subscriber_id
LEFT JOIN high_priority_summary hp
    ON s.subscriber_id = hp.subscriber_id
LEFT JOIN usage_window uw
    ON s.subscriber_id = uw.subscriber_id
   AND uw.month = '2026-10'
ORDER BY s.subscriber_id;
