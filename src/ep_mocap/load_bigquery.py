"""Load the pipeline output to Google BigQuery.

- trials, qa_markers: small tables, loaded whole (WRITE_TRUNCATE).
- timeseries: one row per frame. Partitioned by an integer range on `source_id` and
  clustered by `trial_id`, so a query for one trial scans one partition and a few blocks
  instead of the whole table (cost control).
- Schemas are derived from the Parquet files, so the warehouse always matches the code.

Usage:
  python -m ep_mocap.load_bigquery --project MY_PROJECT --dry-run   # print plan, no GCP calls
  python -m ep_mocap.load_bigquery --project MY_PROJECT             # needs google-cloud-bigquery + credentials
"""
from __future__ import annotations

import argparse
import json

import pyarrow.parquet as pq

from .ingest import load_config
from .pipeline import PROC

ARROW_TO_BQ = {"int64": "INT64", "int32": "INT64", "double": "FLOAT64", "float": "FLOAT64",
               "string": "STRING", "large_string": "STRING", "bool": "BOOL", "dictionary": "STRING"}
SOURCE_ID = {"driveline": 1, "ozkaya": 2}


def bq_schema(path) -> list[dict]:
    """Columns of the Parquet file(s); hive partition keys are added by the caller."""
    if path.is_file():
        schema = pq.read_schema(path)
    else:
        schema = pq.read_schema(next(path.rglob("*.parquet")))
    out = []
    for f in schema:
        if f.name in ("source", "subject") and not path.is_file():
            continue
        t = str(f.type).split("<")[0]
        out.append({"name": f.name, "type": ARROW_TO_BQ.get(t, "STRING"), "mode": "NULLABLE"})
    return out


def plan(project: str) -> list[dict]:
    cfg = load_config()["storage"]["bigquery"]
    ds = f"{project}.{cfg['dataset']}"
    return [
        {"table": f"{ds}.trials", "source": str(PROC / "trials.parquet"), "write": "WRITE_TRUNCATE",
         "schema": bq_schema(PROC / "trials.parquet")},
        {"table": f"{ds}.qa_markers", "source": str(PROC / "qa_markers.parquet"), "write": "WRITE_TRUNCATE",
         "schema": bq_schema(PROC / "qa_markers.parquet")},
        {"table": f"{ds}.timeseries", "source": str(PROC / "timeseries"), "write": "WRITE_TRUNCATE",
         "schema": bq_schema(PROC / "timeseries") + [
             {"name": "source", "type": "STRING", "mode": "REQUIRED"},      # hive partition keys
             {"name": "subject", "type": "STRING", "mode": "REQUIRED"},
             {"name": "source_id", "type": "INT64", "mode": "REQUIRED"}],
         "range_partitioning": {"field": "source_id", "start": 1, "end": 10, "interval": 1},
         "clustering": ["trial_id"]},
    ]


def load(project: str) -> None:
    import pandas as pd
    from google.cloud import bigquery  # optional dependency

    client = bigquery.Client(project=project)
    dataset = f"{project}.{load_config()['storage']['bigquery']['dataset']}"
    client.create_dataset(dataset, exists_ok=True)
    for job in plan(project):
        cfg = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET, write_disposition=job["write"],
            schema=[bigquery.SchemaField(c["name"], c["type"], mode=c["mode"]) for c in job["schema"]])
        if "range_partitioning" in job:
            rp = job["range_partitioning"]
            cfg.range_partitioning = bigquery.RangePartitioning(
                field=rp["field"], range_=bigquery.PartitionRange(start=rp["start"], end=rp["end"], interval=rp["interval"]))
            cfg.clustering_fields = job["clustering"]
            df = pd.read_parquet(job["source"])
            df["source"] = df["source"].astype(str)
            df["subject"] = df["subject"].astype(str)
            df["source_id"] = df["source"].astype(str).map(SOURCE_ID).astype("int64")
            client.load_table_from_dataframe(df, job["table"], job_config=cfg).result()
        else:
            with open(job["source"], "rb") as fh:
                client.load_table_from_file(fh, job["table"], job_config=cfg).result()
        print("loaded", job["table"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        for j in plan(a.project):
            j = {**j, "n_columns": len(j["schema"]), "schema": [c["name"] + ":" + c["type"] for c in j["schema"][:6]] + ["..."]}
            print(json.dumps(j, indent=1))
    else:
        load(a.project)
