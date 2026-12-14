from datetime import date
from pathlib import Path
import hashlib
import json

import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validate_split_config(config):
    """Parse chronological, complete-week split boundaries."""
    names = [
        "history_start",
        "retrieval_train_start",
        "retrieval_train_end_exclusive",
        "ranker_train_end_exclusive",
        "validation_end_exclusive",
        "test_end_exclusive",
    ]
    try:
        bounds = {
            name: pd.Timestamp(date.fromisoformat(config[name]))
            for name in names
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Split boundaries must be ISO dates (YYYY-MM-DD).") from error

    days = config.get("target_days", 7)
    if type(days) is not int or days != 7:
        raise ValueError("Weekly requests require target_days = 7.")

    ordered = [bounds[name] for name in names]
    if ordered[0] > ordered[1] or any(
        left >= right for left, right in zip(ordered[1:], ordered[2:])
    ):
        raise ValueError("Split boundaries must be chronological and nonempty.")

    if any(bound.weekday() != 0 for bound in ordered[1:]):
        raise ValueError("Training and evaluation boundaries must be Mondays.")
    if any(
        (right - left).days % days
        for left, right in zip(ordered[1:], ordered[2:])
    ):
        raise ValueError("Training and evaluation blocks must contain whole weeks.")
    return bounds


def validated_ids(frame, column, name):
    if column not in frame:
        raise ValueError(f"{name} is missing {column}.")
    values = frame[column].astype("string")
    if values.isna().any() or values.str.strip().eq("").any():
        raise ValueError(f"{name}.{column} contains missing or blank IDs.")
    return values


def build_weekly_tables(events, users, catalog, config):
    """Build all cohort requests, weekly target sets and past-only summaries.

    Target counts and outcome flags in the summary are evaluation labels;
    they must never be passed to a recommender as historical features.
    """
    bounds = validate_split_config(config)
    cohort = pd.DataFrame({"user_id": validated_ids(users, "user_id", "users")})
    catalog_ids = validated_ids(catalog, "item_id", "catalog")
    if cohort.empty or cohort["user_id"].duplicated().any():
        raise ValueError("The cohort must contain unique users and cannot be empty.")
    if catalog_ids.empty or catalog_ids.duplicated().any():
        raise ValueError("The catalog must contain unique items and cannot be empty.")
    cohort = cohort.sort_values("user_id").reset_index(drop=True)

    if "event_date" not in events:
        raise ValueError("events is missing event_date.")
    events = pd.DataFrame({
        "user_id": validated_ids(events, "user_id", "events"),
        "item_id": validated_ids(events, "item_id", "events"),
        "event_date": pd.to_datetime(events["event_date"], errors="raise"),
    })
    dates = events["event_date"]
    if dates.isna().any():
        raise ValueError("events.event_date contains missing dates.")
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("events.event_date must contain timezone-naive calendar dates.")
    events = events.loc[events["user_id"].isin(cohort["user_id"])]

    intervals = [
        ("B", bounds["retrieval_train_end_exclusive"], bounds["ranker_train_end_exclusive"]),
        ("C", bounds["ranker_train_end_exclusive"], bounds["validation_end_exclusive"]),
        ("D", bounds["validation_end_exclusive"], bounds["test_end_exclusive"]),
    ]
    history_columns = [
        "history_purchase_records", "history_unique_items", "history_active_days",
    ]
    target_columns = ["target_count", "eligible_target_count"]
    request_frames, target_frames, summary_frames = [], [], []

    for split, start, end in intervals:
        for week_start in pd.date_range(start, end, freq="7D", inclusive="left"):
            requests = cohort.copy()
            requests["week_start"] = week_start
            requests["split"] = split
            requests["request_id"] = (
                requests["user_id"] + ":" + week_start.strftime("%Y-%m-%d")
            )

            history = events.loc[
                (events["event_date"] >= bounds["history_start"])
                & (events["event_date"] < week_start)
            ]
            history_counts = history.groupby("user_id").agg(
                history_purchase_records=("item_id", "size"),
                history_unique_items=("item_id", "nunique"),
                history_active_days=("event_date", "nunique"),
            )

            weekly = events.loc[
                (events["event_date"] >= week_start)
                & (events["event_date"] < week_start + pd.Timedelta(days=7)),
                ["user_id", "item_id"],
            ].drop_duplicates()
            weekly = weekly.merge(
                requests[["user_id", "request_id"]],
                on="user_id", how="inner", validate="many_to_one",
            )
            weekly["is_catalog_eligible"] = weekly["item_id"].isin(catalog_ids)
            target_counts = weekly.groupby("user_id").agg(
                target_count=("item_id", "size"),
                eligible_target_count=("is_catalog_eligible", "sum"),
            )
            summary = requests.merge(
                history_counts, on="user_id", how="left", validate="one_to_one",
            ).merge(
                target_counts, on="user_id", how="left", validate="one_to_one",
            )
            count_columns = history_columns + target_columns
            summary[count_columns] = summary[count_columns].fillna(0).astype("int64")
            summary["has_future_purchase"] = summary["target_count"].gt(0)
            summary["has_eligible_target"] = summary["eligible_target_count"].gt(0)

            request_frames.append(requests)
            target_frames.append(weekly[["request_id", "item_id", "is_catalog_eligible"]])
            summary_frames.append(summary)

    request_columns = ["request_id", "user_id", "week_start", "split"]
    requests = pd.concat(request_frames, ignore_index=True)[request_columns]
    targets = pd.concat(target_frames, ignore_index=True).sort_values(
        ["request_id", "item_id"], ignore_index=True,
    )
    summary = pd.concat(summary_frames, ignore_index=True)[
        request_columns + history_columns + target_columns
        + ["has_future_purchase", "has_eligible_target"]
    ]
    return requests, targets, summary


def file_fingerprint(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def main():
    # 1. Read the existing configuration.
    config_path = PROJECT_ROOT / "configs" / "splits.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    bounds = validate_split_config(config)

    cutoff = date.fromisoformat(
        config["retrieval_train_end_exclusive"]
    )

    transactions_path = (
        PROJECT_ROOT / "data" / "raw" / "transactions_train.csv"
    )
    metadata_path = (
        PROJECT_ROOT / config["data_dir"] / "items.parquet"
    )
    output_dir = PROJECT_ROOT / config["benchmark_dir"]
    data_dir = PROJECT_ROOT / config["data_dir"]
    preparation_path = data_dir / "manifest.json"
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    if (
        bounds["history_start"] < pd.Timestamp(preparation["dates"]["observation_start"])
        or bounds["test_end_exclusive"]
        > pd.Timestamp(preparation["dates"]["observation_end_exclusive"])
    ):
        raise ValueError("Prepared data does not cover the requested history/target intervals.")
    if (
        bounds["retrieval_train_start"] != pd.Timestamp(preparation["dates"]["A_start"])
        or cutoff.isoformat() != preparation["dates"]["A_end_exclusive"]
    ):
        raise ValueError("Training boundaries disagree with the prepared cohort's A period.")

    run = preparation["run"]
    if run not in {"debug", "main"}:
        raise ValueError("Prepared run must be debug or main.")
    cohort_path = data_dir / f"{run}_users.parquet"
    events_path = data_dir / "events.parquet"
    users = pd.read_parquet(cohort_path, columns=["user_id"])
    events = pd.read_parquet(events_path)
    if (
        len(users) != preparation["counts"]["selected_users"]
        or len(events) != preparation["counts"]["transaction_rows"]
        or not events["user_id"].isin(users["user_id"]).all()
    ):
        raise ValueError("Prepared events/cohort disagree with their manifest.")

    # 2. Read the full source transactions and build the catalog.
    query = """
        SELECT
            article_id AS item_id,
            MIN(CAST(t_dat AS DATE)) AS first_seen_date
        FROM read_csv(
            ?,
            header = true,
            all_varchar = true
        )
        WHERE CAST(t_dat AS DATE) < ?
          AND article_id IS NOT NULL
          AND TRIM(article_id) <> ''
        GROUP BY article_id
        ORDER BY article_id
    """

    print(f"Building catalog with dates strictly before {cutoff}...")

    with duckdb.connect() as con:
        catalog = con.execute(
            query,
            [str(transactions_path), cutoff],
        ).df()

    catalog["item_id"] = catalog["item_id"].astype("string")

    # 3. Validate the catalog.
    assert not catalog.empty
    assert catalog["item_id"].notna().all()
    assert catalog["item_id"].str.strip().ne("").all()
    assert catalog["item_id"].is_unique
    assert catalog["item_id"].is_monotonic_increasing
    assert catalog["first_seen_date"].notna().all()
    assert (
        catalog["first_seen_date"] < pd.Timestamp(cutoff)
    ).all()

    # 4. Check that every eligible item has product metadata.
    metadata = pd.read_parquet(
        metadata_path,
        columns=["item_id"],
    )

    assert metadata["item_id"].notna().all()
    assert metadata["item_id"].is_unique

    unmatched = catalog.loc[
        ~catalog["item_id"].isin(metadata["item_id"]),
        "item_id",
    ]

    if not unmatched.empty:
        raise ValueError(
            f"{len(unmatched)} catalog items lack metadata. "
            f"Examples: {unmatched.head(5).tolist()}"
        )

    # 5. Save the catalog.
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = output_dir / "catalog.parquet"

    catalog.to_parquet(catalog_path, index=False)

    # Save the rule used to construct this catalog.
    catalog_manifest = {
        "source_file": "data/raw/transactions_train.csv",
        "prepared_data_manifest": (
            f"{config['data_dir']}/manifest.json"
        ),
        "cutoff_exclusive": cutoff.isoformat(),
        "scope": "all source users and all earlier recorded dates",
        "eligibility_rule": (
            "At least one recorded purchase before the cutoff"
        ),
        "first_seen_definition": (
            "Earliest recorded purchase date in the source CSV"
        ),
        "fixed_for_splits": ["B", "C", "D"],
        "sort_order": "item_id ascending",
        "catalog_items": len(catalog),
        "unmatched_metadata_items": len(unmatched),
    }

    (output_dir / "catalog_manifest.json").write_text(
        json.dumps(catalog_manifest, indent=2),
        encoding="utf-8",
    )

    print(f"Catalog items: {len(catalog):,}")
    print(f"Unmatched metadata items: {len(unmatched):,}")
    print(
        "Earliest first-seen date:",
        catalog["first_seen_date"].min().date(),
    )
    print(
        "Latest first-seen date:",
        catalog["first_seen_date"].max().date(),
    )
    print(catalog.head().to_string(index=False))
    print(f"Saved catalog: {catalog_path}")

    # 6. Prepare evaluation requests and labels, including empty target weeks.
    requests, targets, summary = build_weekly_tables(events, users, catalog, config)
    for name, frame in [
        ("requests", requests),
        ("targets", targets),
        ("request_summary", summary),
    ]:
        path = output_dir / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        print(f"Saved {name}: {len(frame):,} rows -> {path}")

    eligible_targets = int(targets["is_catalog_eligible"].sum())
    empty_requests = int(summary["target_count"].eq(0).sum())
    evaluation_manifest = {
        "schema_version": 1,
        "config": config,
        "prepared_data_manifest": f"{config['data_dir']}/manifest.json",
        "cohort_file": f"{config['data_dir']}/{run}_users.parquet",
        "cohort_selection": preparation["user_pool"],
        "catalog": catalog_manifest,
        "input_fingerprints": {
            "config": file_fingerprint(config_path),
            "prepared_manifest": file_fingerprint(preparation_path),
            "events": file_fingerprint(events_path),
            "cohort": file_fingerprint(cohort_path),
            "catalog": file_fingerprint(catalog_path),
        },
        "temporal_rules": {
            "history": "history_start <= event_date < week_start",
            "targets": "week_start <= event_date < week_start + 7 days",
            "request_population": "Every selected user at every weekly start in B, C and D",
            "target_definition": "Unique item IDs per request; out-of-catalog targets retained",
            "repeat_purchases": "Earlier purchases of target items remain valid history",
            "history_catalog_filter": "None; historically purchased ineligible items remain in history",
        },
        "column_definitions": {
            "history_purchase_records": "Raw transaction rows in the history interval, not verified unit quantity",
            "history_unique_items": "Distinct historical item IDs",
            "history_active_days": "Distinct historical purchase dates",
            "target_count": "Distinct purchased items in the target week",
            "eligible_target_count": "Target items in the frozen catalog",
        },
        "evaluation_only_columns": [
            "target_count", "eligible_target_count", "has_future_purchase", "has_eligible_target",
        ],
        "counts": {
            "users": len(users),
            "catalog_items": len(catalog),
            "requests": len(requests),
            "requests_by_split": {
                name: int(count) for name, count in requests.groupby("split").size().items()
            },
            "target_pairs": len(targets),
            "eligible_target_pairs": eligible_targets,
            "requests_without_future_purchase": empty_requests,
            "requests_with_only_ineligible_targets": int((
                summary["target_count"].gt(0) & summary["eligible_target_count"].eq(0)
            ).sum()),
        },
        "fractions": {
            "requests_without_future_purchase": empty_requests / len(requests),
            "catalog_target_coverage": eligible_targets / len(targets) if len(targets) else None,
        },
        "test_policy": "D labels are prepared for later evaluation; no models are evaluated here",
    }
    evaluation_path = output_dir / "evaluation_manifest.json"
    evaluation_path.write_text(json.dumps(evaluation_manifest, indent=2), encoding="utf-8")
    print("Requests by split:", evaluation_manifest["counts"]["requests_by_split"])
    print(f"Saved evaluation manifest: {evaluation_path}")


if __name__ == "__main__":
    main()
