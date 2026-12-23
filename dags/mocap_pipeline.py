"""Airflow DAG: same functions as the CLI, one task per stage.

download -> process (ingest, QA, signals, events, metrics, Parquet) -> validate
                                                                  \\-> warehouse (DuckDB views)
                                                                  \\-> load_bigquery (only if a GCP project is set)

Set the Airflow Variable EP_GCP_PROJECT to enable the BigQuery load.
Runs weekly by default; reruns are cheap because downloads are checksum-cached.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

try:  # Airflow 3
    from airflow.sdk import Variable, dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task
    from airflow.models import Variable

DEFAULT_ARGS = {"owner": "emerson-performance", "retries": 2, "retry_delay": timedelta(minutes=5)}


@dag(dag_id="ep_mocap_pipeline", schedule="@weekly", start_date=datetime(2026, 12, 1), catchup=False,
     default_args=DEFAULT_ARGS, tags=["biomechanics", "mocap", "ep"],
     doc_md=__doc__)
def ep_mocap_pipeline():

    @task
    def download() -> dict:
        from ep_mocap.download import main
        man = main([1, 2])
        return {"files": int(len(man)), "mb": round(float(man.bytes.sum()) / 1e6)}

    @task
    def process(_: dict) -> dict:
        from ep_mocap.pipeline import run
        res = run()
        if res["qa_status"].get("FAIL", 0) / max(res["n_files"], 1) > 0.25:
            raise ValueError(f"more than 25% of trials failed QA: {res['qa_status']}")  # stop bad loads
        return {k: res[k] for k in ("n_files", "qa_status")}

    @task
    def validate(_: dict) -> dict:
        from ep_mocap.validate import run
        out = run()
        for row in out["published"]:
            if abs(row["diff_in_published_sd"]) > 1.0:
                raise ValueError(f"{row['metric']} is more than 1 SD from the published value")
        return {"published": out["published"]}

    @task
    def warehouse(_: dict) -> str:
        import duckdb
        con = duckdb.connect(str(REPO / "data" / "processed" / "mocap.duckdb"))
        con.execute(f"SET file_search_path = '{REPO}'")
        con.execute((REPO / "sql" / "schema.sql").read_text())
        return "duckdb views refreshed"

    @task
    def load_bigquery(_: dict) -> str:
        project = Variable.get("EP_GCP_PROJECT", default=None)
        if not project:
            return "skipped: EP_GCP_PROJECT not set"
        from ep_mocap.load_bigquery import load
        load(project)
        return f"loaded to {project}"

    p = process(download())
    validate(p)
    warehouse(p)
    load_bigquery(p)


ep_mocap_pipeline()
