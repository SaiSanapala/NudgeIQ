# Milestone 2 data pipeline

## Dataset choice

NudgeIQ uses the [Retailrocket E-commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), published by Retailrocket on Kaggle under **CC BY-NC-SA 4.0**. Its timestamped `view`, `addtocart`, and `transaction` events map directly to NudgeIQ's canonical interactions; item-property and category-tree files provide limited metadata for future implicit-feedback recommendation work.

The source uses anonymized user/item IDs, has no session ID, and has no usable product names, brands, or reliable prices. Most item-property values are hashed. It contains no promotion exposure, treatment, experiment, or recommendation-impression data; none is fabricated.

Download source files outside Git:

```sh
python -m nudgeiq.data.cli download --destination data/raw/retailrocket
```

The downloader uses Kaggle's dataset-download endpoint; Kaggle authorization may be required. `data/raw`, `data/processed`, `data/rejections`, and `artifacts` are ignored by Git.

## Canonical mappings and validation

| Retailrocket field | Canonical field | Rule |
|---|---|---|
| `visitorid` | `user_id` | required string |
| `itemid` | `item_id` | required for Retailrocket events |
| `timestamp` | `event_timestamp` | Unix milliseconds converted to UTC |
| `view` | `view` | direct |
| `addtocart` | `add_to_cart` | direct mapping |
| `transaction` | `purchase` | direct mapping |
| `transactionid` | event metadata | retained only when present |

Rows with missing IDs, invalid/missing timestamps, unknown types, duplicate deterministic IDs, negative prices, or an empty accepted dataset fail validation. Rejections are never silent: `ingest` writes JSONL reports under `data/rejections/` with row identifier, reason, source values, dataset version, and timestamp.

## Versioning, persistence, and splitting

`dataset_versions` records a deterministic version ID from name, source, raw checksum, configuration, and schema version. It stores date range, counts, event counts, and checksums. `ingestion_runs` tracks status and row accounting; `data_quality_results` records aggregate outcomes. PostgreSQL conflict handling makes an identical rerun idempotent.

`users`, `items`, and `interactions` are canonical tables. `split_assignments` is a database table rather than Parquet so metadata APIs and ingestion transactions stay consistent; assignments remain reproducible from a source version and split configuration.

The default is global chronological 70/15/15 splitting. Timestamp ties remain together and assertions require:

```text
max(train timestamp) < min(validation timestamp) < min(test timestamp)
```

The per-user leave-last-N splitter is available for future experimentation but is not the default. No features are calculated here; summaries explicitly state `summary_scope=full_dataset`.

## Commands

```sh
python -m nudgeiq.data.cli validate --fixture
python -m nudgeiq.data.cli summarize --fixture
python -m nudgeiq.data.cli ingest --fixture
python -m nudgeiq.data.cli split DATASET_VERSION_ID
python -m nudgeiq.data.cli ingest --input data/raw/retailrocket/events.csv
```

`validate` and `summarize` are local. `ingest` and `split` require migrated PostgreSQL. The fixture contains 10 users, 20+ items, multiple event types, unordered rows, duplicates, invalid records, timestamp ties, and uneven histories.

## Data dictionary

| Table | Persisted fields |
|---|---|
| `users` | `user_id`, `created_at`, `first_seen_at`, `last_seen_at`, `total_interactions`, `metadata` |
| `items` | `item_id`, `name`, `category_id`, `brand`, `price`, `active`, `created_at`, `metadata` |
| `interactions` | `event_id`, `dataset_version_id`, `user_id`, `item_id`, `event_type`, `event_timestamp`, `session_id`, `source`, `recommendation_request_id`, `experiment_id`, `variant`, `promotion_id`, `metadata`, `ingested_at` |
| `dataset_versions` | version/source/checksum fields, date range, counts, event counts, configuration, schema version, `created_at` |
| `ingestion_runs` | run/version/source/status, timestamps, read/accepted/rejected/duplicate counts, runtime, error, configuration |
| `data_quality_results` | result ID, dataset version, check, pass flag, affected count, details, timestamp |
| `split_assignments` | `event_id`, `dataset_version_id`, `split_name`, `assigned_at`, `split_configuration` |
