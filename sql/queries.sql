
-- Q1: Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT r.subscriber_id) AS subscriber_count

FROM recharges AS r

INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id

INNER JOIN plans AS p
    ON s.plan_id = p.plan_id

WHERE r.status = 'success'

GROUP BY p.plan_name

ORDER BY total_revenue DESC;
