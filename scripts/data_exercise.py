from pathlib import Path
import pandas as pd
import duckdb


out = Path("data/toy")
out.mkdir(parents=True, exist_ok=True)

histories = {
    "U1": ["A", "B"],
    "U2": ["A", "B", "D"],
    "U3": ["A", "D"],
    "U4": ["C", "E", "F", "G"],
    "U5": ["C", "E", "F", "H"],
}

rows = [
    {
        "user_id": user,
        "item_id": item,
        "event_date": f"2020-01-{day:02d}",
    }
    for user, items in histories.items()
    for day, item in enumerate(items, start=1)
]

pd.DataFrame(rows).to_csv(out / "interactions.csv", index=False)

pd.DataFrame({
    "item_id": list("ABCDEFGH"),
    "product_name": [f"Product {item}" for item in "ABCDEFGH"],
}).to_csv(out / "items.csv", index=False)

events = pd.read_csv(
    out / "interactions.csv",
    dtype={"user_id": "string", "item_id": "string"},
    parse_dates=["event_date"],
)
items = pd.read_csv(out / "items.csv", dtype={"item_id": "string"})

joined = events.merge(
    items,
    on="item_id",
    how="left",
    validate="many_to_one",
    indicator=True,
)

assert len(joined) == len(events)
assert joined["_merge"].eq("both").all()

daily = (
    events.groupby(["user_id", "event_date"])
    .size()
    .reset_index(name="purchase_records")
)

joined.to_parquet(out / "joined.parquet", index=False)
daily.to_parquet(out / "daily_counts.parquet", index=False)
con = duckdb.connect()
con.register("events", events)

for filename in [
    "sql/historical_purchases.sql",
    "sql/weekly_popularity.sql",
]:
    query = Path(filename).read_text(encoding="utf-8")
    print(filename)
    print(con.execute(query).df())
    
print(joined.head())
print(daily.head())
print("Transaction rows:", len(events))