from pathlib import Path
from datetime import timedelta
import hashlib
import json
import duckdb
import pandas as pd

con = duckdb.connect()

con.execute("""
    CREATE VIEW events AS
    SELECT
        ordinality AS source_record_number,
        'transactions_train.csv' AS source_file,
        customer_id AS user_id,
        article_id AS item_id,
        TRY_CAST(t_dat AS DATE) AS event_date,
        'purchase' AS event_type,
        TRY_CAST(price AS DOUBLE) AS price,
        sales_channel_id
    FROM read_csv(
        'data/raw/transactions_train.csv',
        header = true,
        all_varchar = true
    ) WITH ORDINALITY
""")

articles = pd.read_csv(
    "data/raw/articles.csv",
    dtype={"article_id": "string"},
)

items = articles.rename(columns={
    "article_id": "item_id",
    "prod_name": "product_name",
    "detail_desc": "description",
    "product_type_name": "product_type",
    "product_group_name": "category",
    "colour_group_name": "color",
})[[
    "item_id", "product_name", "description",
    "product_type", "category", "color",
]].copy()

assert items["item_id"].notna().all()
assert items["item_id"].is_unique

items["image_path"] = (
    "data/raw/images/"
    + items["item_id"].str[:3]
    + "/"
    + items["item_id"]
    + ".jpg"
)

con.register("items", items)

print(con.execute("""
    SELECT
        COUNT(*) AS transaction_rows,
        COUNT(DISTINCT user_id) AS users,
        COUNT(DISTINCT item_id) AS purchased_items,
        MIN(event_date) AS first_date,
        MAX(event_date) AS last_date,
        COUNT(*) FILTER (
            WHERE user_id IS NULL OR TRIM(user_id) = ''
        ) AS missing_user_ids,
        COUNT(*) FILTER (
            WHERE item_id IS NULL OR TRIM(item_id) = ''
        ) AS missing_item_ids,
        COUNT(*) FILTER (
            WHERE event_date IS NULL
        ) AS missing_or_invalid_dates
    FROM events
""").df())
first_date, last_date = con.execute("""
    SELECT MIN(event_date), MAX(event_date)
    FROM events
""").fetchone()

# Monday following the latest fully available Sunday.
end = last_date + timedelta(days=1)
end -= timedelta(days=end.weekday())

start = end - timedelta(weeks=16)
a_start = end - timedelta(weeks=12)
a_end = end - timedelta(weeks=4)

assert first_date <= start

bounds = {
    "observation_start": start.isoformat(),
    "observation_end_exclusive": end.isoformat(),
    "A_start": a_start.isoformat(),
    "A_end_exclusive": a_end.isoformat(),
    "B_end_exclusive": (end - timedelta(weeks=2)).isoformat(),
    "C_end_exclusive": (end - timedelta(weeks=1)).isoformat(),
    "D_end_exclusive": end.isoformat(),
}
print(bounds)

pool = con.execute("""
    SELECT DISTINCT user_id
    FROM events
    WHERE event_date >= ?
      AND event_date < ?
      AND user_id IS NOT NULL
      AND TRIM(user_id) <> ''
""", [a_start, a_end]).df()["user_id"].tolist()

SEED = 42

def sample_key(user_id):
    value = f"{SEED}:{user_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest(), user_id

ordered_users = sorted(pool, key=sample_key)
main_users = ordered_users[:20000]
debug_users = main_users[:2000]

assert debug_users

RUN = "debug"
selected_users = debug_users if RUN == "debug" else main_users

con.register(
    "selected_users",
    pd.DataFrame({"user_id": selected_users}),
)

selected_events = con.execute("""
    SELECT e.*
    FROM events e
    JOIN selected_users s USING (user_id)
    WHERE event_date >= ?
      AND event_date < ?
""", [start, end]).df()

daily = (
    selected_events
    .groupby(["user_id", "item_id", "event_date"])
    .size()
    .reset_index(name="purchase_record_count")
)
daily["purchased"] = 1

joined = selected_events.merge(
    items,
    on="item_id",
    how="left",
    validate="many_to_one",
    indicator=True,
)

assert len(joined) == len(selected_events)

print("Join status:")
print(joined["_merge"].value_counts())

items["local_image_present"] = items["image_path"].map(
    lambda value: Path(value).is_file()
)

print("Metadata rows:", len(items))

print(con.execute("""
    SELECT COUNT(*) AS unmatched_transaction_rows
    FROM events e
    LEFT JOIN items i ON e.item_id = i.item_id
    WHERE i.item_id IS NULL
""").df())

out = Path(f"data/processed/{RUN}")
out.mkdir(parents=True, exist_ok=True)

selected_events.to_parquet(out / "events.parquet", index=False)
daily.to_parquet(out / "daily_purchases.parquet", index=False)
items.to_parquet(out / "items.parquet", index=False)

pd.DataFrame({"user_id": main_users}).to_parquet(
    out / "main_users.parquet", index=False
)
pd.DataFrame({"user_id": debug_users}).to_parquet(
    out / "debug_users.parquet", index=False
)

joined.head(1000).to_parquet(
    out / "joined_preview.parquet", index=False
)

source_files = {}

for name in ["articles.csv", "transactions_train.csv"]:
    path = Path("data/raw") / name
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()

    source_files[name] = {
        "sha256": digest,
        "bytes": path.stat().st_size,
    }

manifest = {
    "schema_version": 1,
    "run": RUN,
    "sampling_seed": SEED,
    "sampling_algorithm": "SHA256(seed:user_id), then user_id",
    "user_pool": "Users with purchases in A",
    "dates": bounds,
    "source_files": source_files,
    "counts": {
        "selected_users": len(selected_users),
        "transaction_rows": len(selected_events),
        "daily_purchase_rows": len(daily),
        "purchased_items": selected_events["item_id"].nunique(),
        "metadata_items": len(items),
    },
}

(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)