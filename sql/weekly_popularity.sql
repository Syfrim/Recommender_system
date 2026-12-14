SELECT
    CAST(DATE_TRUNC('week', event_date) AS DATE) AS week_start,
    item_id,
    COUNT(*) AS purchase_records,
    COUNT(DISTINCT user_id) AS unique_buyers
FROM events
WHERE event_date < DATE '2020-01-05'
GROUP BY 1, 2
ORDER BY week_start, unique_buyers DESC, item_id;