SELECT
    user_id,
    COUNT(*) AS historical_purchase_records,
    COUNT(DISTINCT item_id) AS historical_unique_items
FROM events
WHERE event_date < DATE '2020-01-05'
GROUP BY user_id
ORDER BY user_id;